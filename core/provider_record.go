package core

import "encoding/json"

// The endpoint formats a provider's usage object can come in, as named by
// ProviderRecord.API.
const (
	// ProviderAPIChatCompletions is the Chat Completions format
	// (prompt_tokens, completion_tokens, ...).
	ProviderAPIChatCompletions = "chat_completions"
	// ProviderAPIResponses is the Responses format (input_tokens,
	// output_tokens, ...).
	ProviderAPIResponses = "responses"
)

// ProviderRecord is what a provider sent about one response, exactly as it
// sent it: its own id for the response, the model it says served it, and its
// usage object whole, with any field Usage does not hold (a cost, for
// example). API names the endpoint format the record came in, one of
// ProviderAPIChatCompletions and ProviderAPIResponses, so the usage object
// can be read by its own field names; it is empty when the provider sent none
// of the other three. A field the provider did not send is empty, and Usage
// is nil when no usage object arrived. It is not serialized with the response.
type ProviderRecord struct {
	ResponseID string
	ModelName  string
	Usage      json.RawMessage
	API        string
}
