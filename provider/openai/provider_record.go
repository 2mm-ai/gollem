package openai

import (
	"encoding/json"
	"strings"
)

// keepChunkRecord keeps what a Chat Completions chunk says about the
// provider's own record of the response: the first non-empty id, the model
// the provider names (before any resolution), and its usage object as sent.
func (s *streamedResponse) keepChunkRecord(data []byte, chunk *apiChunk) {
	if s.provider.ResponseID == "" && chunk.ID != "" {
		s.provider.ResponseID = chunk.ID
	}
	if model := strings.TrimSpace(chunk.Model); model != "" {
		s.provider.ModelName = model
	}
	if chunk.Usage != nil {
		var raw struct {
			Usage json.RawMessage `json:"usage"`
		}
		if json.Unmarshal(data, &raw) == nil {
			s.provider.Usage = raw.Usage
		}
	}
}

// keepEventRecord keeps what a Responses event's response object says about
// the provider's own record of the response: its id, the model it names, and
// its usage object as sent. Only the events that carry the response object
// are read. A failed response's usage is also kept as the stream's usage, as
// an incomplete response's is.
func (s *responsesStreamedResponse) keepEventRecord(event *responsesStreamEvent) {
	switch event.Type {
	case "response.created", "response.in_progress", "response.completed",
		"response.done", "response.incomplete", "response.failed":
	default:
		return
	}
	var resp struct {
		ID    string          `json:"id"`
		Model string          `json:"model"`
		Usage json.RawMessage `json:"usage"`
	}
	if len(event.Response) == 0 || json.Unmarshal(event.Response, &resp) != nil {
		return
	}
	if resp.ID != "" {
		s.provider.ResponseID = resp.ID
	}
	if model := strings.TrimSpace(resp.Model); model != "" {
		s.provider.ModelName = model
	}
	if len(resp.Usage) == 0 || string(resp.Usage) == "null" {
		return
	}
	s.provider.Usage = resp.Usage
	if event.Type == "response.failed" {
		var usage responsesUsage
		if json.Unmarshal(resp.Usage, &usage) == nil {
			s.usage = mapResponsesUsage(usage)
		}
	}
}
