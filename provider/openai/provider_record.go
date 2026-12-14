package openai

import (
	"bytes"
	"encoding/json"
	"io"
	"strings"

	"github.com/fugue-labs/gollem/core"
)

// recordOf reads the provider's own record from a JSON object: its top-level
// id, model and usage. Each is decoded on its own, so a value of the wrong
// shape (or a count too large for an int) loses nothing else. The usage is
// kept as sent. api is set only when at least one of the three is found.
func recordOf(data []byte, api string) core.ProviderRecord {
	var raw struct {
		ID    json.RawMessage `json:"id"`
		Model json.RawMessage `json:"model"`
		Usage json.RawMessage `json:"usage"`
	}
	if json.NewDecoder(bytes.NewReader(data)).Decode(&raw) != nil {
		return core.ProviderRecord{}
	}
	var record core.ProviderRecord
	var id, model string
	if json.Unmarshal(raw.ID, &id) == nil {
		record.ResponseID = id
	}
	if json.Unmarshal(raw.Model, &model) == nil {
		record.ModelName = strings.TrimSpace(model)
	}
	if len(raw.Usage) > 0 && string(raw.Usage) != "null" {
		record.Usage = raw.Usage
	}
	if record.ResponseID != "" || record.ModelName != "" || record.Usage != nil {
		record.API = api
	}
	return record
}

// decodeWithRecord decodes a whole JSON response body into v, as
// json.NewDecoder(body).Decode(v) does, and returns the record read from the
// same bytes, so the usage object is the one the provider sent.
func decodeWithRecord(body io.Reader, v any, api string) (core.ProviderRecord, error) {
	var kept bytes.Buffer
	if err := json.NewDecoder(io.TeeReader(body, &kept)).Decode(v); err != nil {
		return core.ProviderRecord{}, err
	}
	return recordOf(kept.Bytes(), api), nil
}

// readProviderErrorRecord reads an error body as
// readProviderErrorClassification does and returns its classification, with
// the record read from the same capped bytes. The record's API is the format
// of the endpoint the request was sent to.
func readProviderErrorRecord(body io.Reader, endpoint string) (string, core.ProviderRecord) {
	if body == nil {
		return readProviderErrorClassification(nil), core.ProviderRecord{}
	}
	var kept bytes.Buffer
	classification := readProviderErrorClassification(io.TeeReader(body, &kept))
	read := kept.Bytes()
	if len(read) > maxProviderErrorBodyBytes {
		read = read[:maxProviderErrorBodyBytes]
	}
	api := core.ProviderAPIResponses
	if endpoint == chatCompletionsEndpoint {
		api = core.ProviderAPIChatCompletions
	}
	return classification, recordOf(read, api)
}

// keepChunkRecord keeps what a Chat Completions chunk says about the
// provider's own record of the response: the first non-empty id, the model
// the provider names (before any resolution), and its usage object as sent.
func (s *streamedResponse) keepChunkRecord(data []byte) {
	record := recordOf(data, core.ProviderAPIChatCompletions)
	if s.provider.ResponseID == "" {
		s.provider.ResponseID = record.ResponseID
	}
	if record.ModelName != "" {
		s.provider.ModelName = record.ModelName
	}
	if record.Usage != nil {
		s.provider.Usage = record.Usage
	}
	if record.API != "" {
		s.provider.API = record.API
	}
}

// keepEventRecord keeps what a Responses event's response object says about
// the provider's own record of the response: its id, the model it names, and
// its usage object as sent. Only the events that carry the response object
// are read. A failed response's usage is also kept as the stream's usage, as
// an incomplete response's is.
func (s *responsesStreamedResponse) keepEventRecord(event *responsesStreamEvent) {
	switch event.Type {
	case "response.created", "response.queued", "response.in_progress",
		"response.completed", "response.done", "response.incomplete",
		"response.failed":
	default:
		return
	}
	record := recordOf(event.Response, core.ProviderAPIResponses)
	if record.ResponseID != "" {
		s.provider.ResponseID = record.ResponseID
	}
	if record.ModelName != "" {
		s.provider.ModelName = record.ModelName
	}
	if record.API != "" {
		s.provider.API = record.API
	}
	if record.Usage == nil {
		return
	}
	s.provider.Usage = record.Usage
	if event.Type == "response.failed" {
		var usage responsesUsage
		if json.Unmarshal(record.Usage, &usage) == nil {
			s.usage = mapResponsesUsage(usage)
		}
	}
}

// optionalCount is a token count that never fails the decode around it: a
// value that is not an integer that fits an int is read as absent (zero).
// The usage object kept in the record still carries it as sent.
type optionalCount int

func (c *optionalCount) UnmarshalJSON(data []byte) error {
	var n int
	if json.Unmarshal(data, &n) == nil {
		*c = optionalCount(n)
	}
	return nil
}
