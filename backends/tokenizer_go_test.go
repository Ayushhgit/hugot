package backends

import (
	"slices"
	"testing"
)

const unigramTokenizerJSON = `{
  "added_tokens": [
    {"id": 0, "content": "[CLS]", "special": true, "normalized": false},
    {"id": 1, "content": "[SEP]", "special": true, "normalized": false},
    {"id": 2, "content": "<unk>", "special": true, "normalized": false},
    {"id": 9, "content": "<<ENT>>", "special": false, "normalized": true}
  ],
  "normalizer": null,
  "pre_tokenizer": {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always", "split": true},
  "post_processor": {
    "type": "TemplateProcessing",
    "single": [{"SpecialToken": {"id": "[CLS]", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}, {"SpecialToken": {"id": "[SEP]", "type_id": 0}}],
    "pair": [],
    "special_tokens": {"[CLS]": {"id": "[CLS]", "ids": [0], "tokens": ["[CLS]"]}, "[SEP]": {"id": "[SEP]", "ids": [1], "tokens": ["[SEP]"]}}
  },
  "decoder": null,
  "model": {
    "type": "Unigram",
    "unk_id": 2,
    "vocab": [["[CLS]", 0], ["[SEP]", 0], ["<unk>", 0], ["▁", -2], ["Munich", -13], ["▁Munic", -14], ["h", -7],
      ["a", -3], ["b", -3], ["<<ENT>>", 0]]
  }
}`

func TestEncodeWordUnigram(t *testing.T) {
	model := &Model{}
	if err := loadGoTokenizer([]byte(unigramTokenizerJSON), model); err != nil {
		t.Fatal(err)
	}
	prefix, suffix := model.Tokenizer.SpecialTokens()
	if !slices.Equal(prefix, []int{0}) || !slices.Equal(suffix, []int{1}) {
		t.Fatalf("special tokens = %v %v, want [0] [1]", prefix, suffix)
	}
	for word, want := range map[string][]int{"Munich": {3, 4}, "Munich Munich": {3, 4, 3, 4}, "<<ENT>>": {9}, "ab": {3, 7, 8}} {
		if got := model.Tokenizer.EncodeWord(word); !slices.Equal(got, want) {
			t.Errorf("EncodeWord(%q) = %v, want %v", word, got, want)
		}
	}
}

func TestTokenizeInputsTruncatesText(t *testing.T) {
	model := &Model{MaxInputTokens: 5}
	if err := loadGoTokenizer([]byte(unigramTokenizerJSON), model); err != nil {
		t.Fatal(err)
	}
	if err := allInputTokensGo(&BasePipeline{Model: model}); err != nil {
		t.Fatal(err)
	}
	batch := NewBatch(1)
	tokenizeInputsGo(batch, model.Tokenizer, []string{"ab ab ab"})
	input := batch.Input[0]
	if want := []string{"[CLS]", "▁", "a", "b", "[SEP]"}; !slices.Equal(input.Tokens, want) {
		t.Errorf("tokens = %v, want %v", input.Tokens, want)
	}
	if want := []uint32{1, 0, 0, 0, 1}; !slices.Equal(input.SpecialTokensMask, want) {
		t.Errorf("special tokens mask = %v, want %v", input.SpecialTokensMask, want)
	}
	if want := [2]uint{1, 2}; input.Offsets[3] != want {
		t.Errorf("offsets of the last token = %v, want %v", input.Offsets[3], want)
	}
}

func TestTokenizeInputPairsTruncatesLongestFirst(t *testing.T) {
	for _, tt := range []struct {
		name          string
		limit         int
		first, second string
		want          []string
	}{
		{"fits", 9, "ab", "ba", []string{"[CLS]", "▁", "a", "b", "[SEP]", "▁", "b", "a", "[SEP]"}},
		{"long first", 9, "ab ab ab", "ba", []string{"[CLS]", "▁", "a", "b", "[SEP]", "▁", "b", "a", "[SEP]"}},
		{"long second", 9, "ab", "ba ba ba", []string{"[CLS]", "▁", "a", "b", "[SEP]", "▁", "b", "a", "[SEP]"}},
		{"both long", 8, "ab ab ab", "ba ba", []string{"[CLS]", "▁", "a", "b", "[SEP]", "▁", "b", "[SEP]"}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			model := &Model{MaxInputTokens: tt.limit}
			if err := loadGoTokenizer([]byte(unigramTokenizerJSON), model); err != nil {
				t.Fatal(err)
			}
			batch := NewBatch(1)
			tokenizeInputPairsGo(batch, model.Tokenizer, [][2]string{{tt.first, tt.second}}, "[SEP]")
			if got := batch.Input[0].Tokens; !slices.Equal(got, tt.want) {
				t.Errorf("tokens = %v, want %v", got, tt.want)
			}
		})
	}
}
