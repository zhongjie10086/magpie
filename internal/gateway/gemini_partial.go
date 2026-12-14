package gateway

import (
	"errors"
	"strconv"
	"strings"

	"github.com/tidwall/gjson"
)

// With streamFunctionCallArguments, one call can span many parts. Only
// the first has to name it. A part can end a string, the call, or both.
// Keep the path to the last value, not the (possibly long) value itself.
type geminiPartialCall struct {
	id, name string
	path     []geminiArgLevel
	open     string // jsonPath of a string still arriving
}

type geminiArgLevel struct {
	key  string
	seen map[string]bool
}

var errGeminiArgument = errors.New("invalid streamed Gemini function argument")

func (d *codeAssistDecoder) functionCall(p gPart, emit func(Event)) error {
	f := p.FunctionCall
	// A relay can send null or an empty list alongside ordinary args.
	var pieces []gjson.Result
	if len(f.PartialArgs) != 0 && string(f.PartialArgs) != "null" {
		args := gjson.ParseBytes(f.PartialArgs)
		if !args.IsArray() {
			return errGeminiArgument
		}
		pieces = args.Array()
	}
	args := string(f.Args)
	if args == "" || args == "null" {
		args = "{}"
	}
	if d.partial == nil {
		partial := f.WillContinue || len(pieces) != 0
		if partial && f.Name == "" {
			return errGeminiArgument
		}
		id := f.ID
		if id == "" {
			id = "call_" + newID()
		}
		d.tools = true
		// Its signature rides in the id, and comes back off it
		// (signedID, unsignCalls), as on chat (#687, #1445).
		emit(Event{Kind: KToolStart, ID: signedID(id, p.Signature), Name: toolOfCall(f.Name)})
		if !partial {
			emit(Event{Kind: KToolArgs, Text: args})
			return nil
		}
		d.partial = &geminiPartialCall{id: f.ID, name: f.Name}
	}
	c := d.partial
	if (f.Name != "" && f.Name != c.name) || (f.ID != "" && f.ID != c.id) || args != "{}" {
		return errGeminiArgument
	}
	var b []byte
	for _, arg := range pieces {
		var err error
		b, err = c.appendArg(b, arg)
		if err != nil {
			return err
		}
	}
	if !f.WillContinue {
		if c.open != "" {
			return errEndedShort
		}
		if len(c.path) == 0 {
			b = append(b, '{', '}')
		} else {
			b = c.closeTo(b, 0)
		}
		d.partial = nil
	}
	if len(b) > 0 {
		emit(Event{Kind: KToolArgs, Text: string(b)})
	}
	return nil
}

func (c *geminiPartialCall) appendArg(b []byte, arg gjson.Result) ([]byte, error) {
	path := arg.Get("jsonPath").Str
	more := arg.Get("willContinue")
	if more.Exists() && more.Type != gjson.True && more.Type != gjson.False {
		return nil, errGeminiArgument
	}
	if c.open != "" {
		if c.open != path {
			return nil, errGeminiArgument
		}
	} else {
		var err error
		// A substring from gjson can keep the whole chunk alive.
		b, err = c.next(b, strings.Clone(path))
		if err != nil {
			return nil, err
		}
	}
	s, n, v, null := arg.Get("stringValue"), arg.Get("numberValue"), arg.Get("boolValue"), arg.Get("nullValue")
	var values int
	for _, part := range []gjson.Result{s, n, v, null} {
		if part.Exists() {
			values++
		}
	}
	// Google can end a string with just its path and no value.
	if values == 0 && c.open != "" && !more.Bool() {
		c.open = ""
		return append(b, '"'), nil
	}
	if values != 1 || (more.Bool() || c.open != "") && s.Type != gjson.String {
		return nil, errGeminiArgument
	}
	switch {
	case s.Type == gjson.String:
		// Keep the original JSON escaping and only the outer quotes.
		raw := s.Raw
		if c.open != "" {
			raw = raw[1:]
		}
		c.open = ""
		if more.Bool() {
			c.open = strings.Clone(path)
			raw = raw[:len(raw)-1]
		}
		return append(b, raw...), nil
	case n.Type == gjson.Number:
		return append(b, n.Raw...), nil
	case v.Type == gjson.True || v.Type == gjson.False:
		return append(b, v.Raw...), nil
	case null.Exists():
		return append(b, "null"...), nil
	}
	return nil, errGeminiArgument
}

// next moves between consecutive leaves of the argument object, e.g.
// $.items[0].name to $.items[1].name closes one object and opens the
// next in the same array. A gap in an array would change the indices.
func (c *geminiPartialCall) next(b []byte, path string) ([]byte, error) {
	if !strings.HasPrefix(path, "$.") || strings.Contains(path, ".[") {
		return nil, errGeminiArgument
	}
	// A path names a single leaf, with .field and [index] selectors.
	keys := strings.Split(strings.ReplaceAll(path[2:], "[", ".["), ".")
	i := 0
	for i < len(c.path) && i < len(keys) && c.path[i].key == keys[i] {
		i++
	}
	if i == len(keys) || i > 0 && i == len(c.path) {
		// The same leaf twice, or a scalar where a container has to be.
		return nil, errGeminiArgument
	}
	b = c.closeTo(b, i+1)
	for _, key := range keys[i:] {
		if key == "" {
			return nil, errGeminiArgument
		}
		array := key[0] == '['
		index := 0
		if i < len(c.path) {
			parent := &c.path[i]
			if array != (parent.key[0] == '[') {
				return nil, errGeminiArgument
			}
			if array {
				index, _ = strconv.Atoi(parent.key[1 : len(parent.key)-1])
				index++
			} else {
				// Reopening a finished key would silently replace its value.
				if parent.seen == nil {
					parent.seen = make(map[string]bool)
				}
				parent.seen[parent.key] = true
				if parent.seen[key] {
					return nil, errGeminiArgument
				}
			}
			parent.key = key
			b = append(b, ',')
		} else {
			c.path = append(c.path, geminiArgLevel{key: key})
			if array {
				b = append(b, '[')
			} else {
				b = append(b, '{')
			}
		}
		if array {
			if key != "["+strconv.Itoa(index)+"]" {
				return nil, errGeminiArgument
			}
		} else {
			b = append(appendJSONString(b, key), ':')
		}
		i++
	}
	return b, nil
}

func (c *geminiPartialCall) closeTo(b []byte, depth int) []byte {
	for len(c.path) > depth {
		last := len(c.path) - 1
		if c.path[last].key[0] == '[' {
			b = append(b, ']')
		} else {
			b = append(b, '}')
		}
		c.path[last] = geminiArgLevel{}
		c.path = c.path[:last]
	}
	return b
}
