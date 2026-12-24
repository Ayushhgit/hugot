package backends

import (
	"fmt"
	"slices"
	"strings"

	"github.com/gomlx/go-huggingface/tokenizers/api"
	"github.com/gomlx/go-huggingface/tokenizers/hftokenizer"
	"github.com/knights-analytics/hugot/util/safeconv"
)

type GoTokenizer struct {
	Tokenizer     *hftokenizer.Tokenizer
	TypeIDs       bool
	AttentionMask bool
	prefix        []int
	suffix        []int
}

func loadGoTokenizer(tokenizerBytes []byte, model *Model) error {
	tk, tkErr := hftokenizer.NewFromContent(nil, tokenizerBytes)
	if tkErr != nil {
		return tkErr
	}

	goOptions, typeIDs, attentionMask, optErr := getGoTokenizerOptions(model)
	if optErr != nil {
		return optErr
	}

	optErr = tk.With(goOptions)
	if optErr != nil {
		return optErr
	}

	goTK := &GoTokenizer{Tokenizer: tk, TypeIDs: typeIDs, AttentionMask: attentionMask}
	goTK.loadWordEncoding()
	model.Tokenizer = &Tokenizer{
		GoTokenizer:      goTK,
		MaxAllowedTokens: model.MaxInputTokens,
		close: func() error {
			return nil
		},
	}
	return nil
}

func getGoTokenizerOptions(model *Model) (api.EncodeOptions, bool, bool, error) {
	var encodeOptions api.EncodeOptions
	var typeIDs, attentionMask bool
	for _, input := range model.InputsMeta {
		switch input.Name {
		case "input_ids":
			continue
		case "token_type_ids":
			typeIDs = true
		case "attention_mask":
			attentionMask = true
		case "position_ids", "piece_ids", "piece_lengths", "words_mask", "text_lengths", "span_idx", "span_mask", "forward_hidden", "forward_cell", "backward_hidden", "backward_cell", "inputs_embeds", "audio_codes", "image_ids", "option_index":
			continue
		default:
			// Skip inputs that are handled at the model level
			lowerName := strings.ToLower(input.Name)
			if strings.HasPrefix(lowerName, "past_key_values") ||
				strings.Contains(lowerName, "pixel_values") ||
				lowerName == "pixel_mask" ||
				strings.Contains(lowerName, "image") ||
				lowerName == "input_values" ||
				lowerName == "input_features" ||
				lowerName == "waveform" ||
				lowerName == "audio" ||
				isMediaFeaturesInput(lowerName) {
				continue
			}
			return encodeOptions, false, false, fmt.Errorf("input %s not recognized", input.Name)
		}
	}
	encodeOptions.AddSpecialTokens = true
	encodeOptions.MaxLen = model.MaxInputTokens
	return encodeOptions, typeIDs, attentionMask, nil
}

func tokenizeInputsGo(batch *PipelineBatch, tk *Tokenizer, inputs []string) {
	outputs := make([]TokenizedInput, len(inputs))
	for i, input := range inputs {
		encoding := tk.GoTokenizer.Tokenizer.EncodeWithAnnotations(input)
		if excess := excessTokens(tk, encoding); excess > 0 {
			end := len(encoding.IDs) - len(tk.GoTokenizer.suffix)
			cutTokens(&encoding, max(0, end-excess), end)
		}
		outputs[i] = newTokenizedInputGo(tk, input, encoding)
	}
	setTokenizedInputs(batch, outputs)
}

func tokenizeInputPairsGo(batch *PipelineBatch, tk *Tokenizer, inputs [][2]string, sepToken string) {
	outputs := make([]TokenizedInput, len(inputs))
	separator := sepToken
	if sepToken == "</s>" {
		separator = sepToken + sepToken
	}
	for i, inputPair := range inputs {
		text := inputPair[0] + separator + inputPair[1]
		encoding := tk.GoTokenizer.Tokenizer.EncodeWithAnnotations(text)
		if excess := excessTokens(tk, encoding); excess > 0 {
			// The separator splits the text before tokenization, so the first text has the same tokens on its own.
			firstStart := len(tk.GoTokenizer.prefix)
			firstEnd := firstStart + len(encodeWordGo(tk, inputPair[0]))
			secondStart := firstStart + len(encodeWordGo(tk, inputPair[0]+separator))
			secondEnd := len(encoding.IDs) - len(tk.GoTokenizer.suffix)
			first, second := firstEnd-firstStart, secondEnd-secondStart
			keepFirst, keepSecond := longestFirst(first, second, max(0, first+second-excess))
			cutTokens(&encoding, secondStart+keepSecond, secondEnd)
			cutTokens(&encoding, firstStart+keepFirst, firstEnd)
		}
		outputs[i] = newTokenizedInputGo(tk, text, encoding)
	}
	setTokenizedInputs(batch, outputs)

	if tk.GoTokenizer.TypeIDs && sepToken == "[SEP]" {
		patchBertSequenceTokenTypeIDs(batch, sepToken)
	}
}

// excessTokens returns how many tokens an encoding has over the model's limit.
func excessTokens(tk *Tokenizer, encoding api.AnnotatedEncoding) int {
	if tk.MaxAllowedTokens <= 0 {
		return 0
	}
	return max(0, len(encoding.IDs)-tk.MaxAllowedTokens)
}

// cutTokens removes the tokens in [start, end) from an encoding.
func cutTokens(encoding *api.AnnotatedEncoding, start, end int) {
	encoding.IDs = slices.Delete(encoding.IDs, start, end)
	if len(encoding.Spans) > 0 {
		encoding.Spans = slices.Delete(encoding.Spans, start, end)
	}
	if len(encoding.SpecialTokensMask) > 0 {
		encoding.SpecialTokensMask = slices.Delete(encoding.SpecialTokensMask, start, end)
	}
}

// longestFirst returns how many tokens to keep of each text of a pair so that they fit in limit. It shortens the
// longer text down to the length of the other one, then both equally, like Hugging Face's "longest_first".
func longestFirst(first, second, limit int) (keepFirst, keepSecond int) {
	shorter := min(first, second)
	longer := max(shorter, limit-shorter)
	if shorter+longer > limit {
		shorter = limit / 2
		longer = limit - shorter
	}
	if first <= second {
		return shorter, longer
	}
	return longer, shorter
}

func newTokenizedInputGo(tk *Tokenizer, raw string, encoding api.AnnotatedEncoding) TokenizedInput {
	numTokens := len(encoding.IDs)
	var typeIDs []int
	if tk.GoTokenizer.TypeIDs {
		typeIDs = make([]int, numTokens) // defaults to 0
	}
	var attentionMask []int
	maxAttentionIndex := 0
	if tk.GoTokenizer.AttentionMask {
		attentionMask = make([]int, numTokens)
		for j := range numTokens {
			attentionMask[j] = 1
		}
		maxAttentionIndex = numTokens - 1
	}
	return TokenizedInput{
		Raw:               raw,
		Tokens:            getGoTokens(encoding.IDs, tk),
		TokenIDs:          safeconv.IntSliceToUint32Slice(encoding.IDs),
		TypeIDs:           safeconv.IntSliceToUint32Slice(typeIDs),
		AttentionMask:     safeconv.IntSliceToUint32Slice(attentionMask),
		MaxAttentionIndex: maxAttentionIndex,
		SpecialTokensMask: safeconv.IntSliceToUint32Slice(encoding.SpecialTokensMask),
		Offsets:           convertGoOffsets(encoding.Spans), // we need the offsets here for postprocessing later
	}
}

func setTokenizedInputs(batch *PipelineBatch, inputs []TokenizedInput) {
	maxSequence := 0
	for _, input := range inputs {
		maxSequence = max(maxSequence, input.MaxAttentionIndex)
	}
	batch.Input = inputs
	batch.MaxSequenceLength = maxSequence + 1
}

func decodeGo(tokens []uint32, tokenizer *Tokenizer) string {
	return tokenizer.GoTokenizer.Tokenizer.Decode(safeconv.Uint32SliceToIntSlice(tokens))
}

func getGoTokens(ids []int, tokenizer *Tokenizer) []string {
	tokens := make([]string, len(ids))
	tk := tokenizer.GoTokenizer.Tokenizer
	for i, id := range ids {
		if tok, found := tk.IDToToken(id); found {
			tokens[i] = tok
		} else {
			tokens[i] = tk.Decode([]int{id})
		}
	}
	return tokens
}

func convertGoOffsets(spans []api.TokenSpan) [][2]uint {
	offsets := make([][2]uint, len(spans))
	for j, span := range spans {
		var start, end uint
		if span.Start > 0 {
			start = uint(span.Start)
		} else {
			start = 0
		}
		if span.End > 0 {
			end = uint(span.End)
		} else {
			end = 0
		}
		offsets[j] = [2]uint{start, end}
	}
	return offsets
}

func allInputTokensGo(pipeline *BasePipeline) error {
	err := pipeline.Model.Tokenizer.GoTokenizer.Tokenizer.With(api.EncodeOptions{
		AddSpecialTokens:         true,
		IncludeSpans:             true,
		IncludeSpecialTokensMask: true,
	})
	return err
}

// loadWordEncoding finds the post-processor's special tokens by encoding an empty text and a one-letter text.
func (t *GoTokenizer) loadWordEncoding() {
	a, b := t.Tokenizer.Encode("a"), t.Tokenizer.Encode("")
	lead, trail := 0, 0
	for lead < len(b) && a[lead] == b[lead] {
		lead++
	}
	for trail < len(b)-lead && a[len(a)-1-trail] == b[len(b)-1-trail] {
		trail++
	}
	t.prefix, t.suffix = a[:lead], a[len(a)-trail:]
}

func encodeWordGo(tk *Tokenizer, word string) []int {
	t := tk.GoTokenizer
	ids := t.Tokenizer.Encode(word)
	return ids[min(len(t.prefix), len(ids)):max(len(ids)-len(t.suffix), len(t.prefix))]
}
