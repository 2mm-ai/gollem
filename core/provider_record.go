package core

import "encoding/json"

// ProviderRecord is what a provider sent about one response, exactly as it
// sent it: its own id for the response, the model it says served it, and its
// usage object whole, with any field Usage does not hold (a cost, for
// example). A field the provider did not send is empty, and Usage is nil when
// no usage object arrived. It is not serialized with the response.
type ProviderRecord struct {
	ResponseID string
	ModelName  string
	Usage      json.RawMessage
}
