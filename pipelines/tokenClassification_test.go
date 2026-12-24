package pipelines

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/knights-analytics/hugot/backends"
	"github.com/knights-analytics/hugot/util/fileutil"
)

const (
	uncasedWordPieceJSON = `{
  "added_tokens": [{"id": 0, "content": "[UNK]", "special": true, "normalized": false}],
  "normalizer": {"type": "BertNormalizer", "clean_text": true, "handle_chinese_chars": true, "strip_accents": null, "lowercase": true},
  "pre_tokenizer": {"type": "BertPreTokenizer"},
  "post_processor": null,
  "decoder": {"type": "WordPiece", "prefix": "##", "cleanup": true},
  "model": {
    "type": "WordPiece",
    "unk_token": "[UNK]",
    "continuing_subword_prefix": "##",
    "max_input_chars_per_word": 100,
    "vocab": {"[UNK]": 0, "in": 1, "zurich": 2, "winter": 3, "##thur": 4}
  }
}`
	metaspaceJSON = `{
  "added_tokens": [{"id": 0, "content": "<unk>", "special": true, "normalized": false}],
  "normalizer": null,
  "pre_tokenizer": {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always", "split": true},
  "post_processor": null,
  "decoder": {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always", "split": true},
  "model": {
    "type": "Unigram",
    "unk_id": 0,
    "vocab": [["<unk>", 0], ["▁in", -1], ["▁Winter", -1], ["thur", -1], ["▁Bern", -1]]
  }
}`
)

func TestTokenClassificationWordAggregation(t *testing.T) {
	const outside, location = 0, 1
	type span struct{ start, end uint }
	tests := []struct {
		name       string
		tokenizer  string
		unknown    string
		splitWords bool
		text       string
		tokens     []string
		labels     []int
		want       []span
	}{
		{
			name:      "WordPiece continuation",
			tokenizer: uncasedWordPieceJSON, unknown: "[UNK]", text: "in Winterthur",
			tokens: []string{"in", "winter", "##thur"}, labels: []int{outside, location, outside}, want: []span{{3, 13}},
		},
		{
			name:      "WordPiece word that normalization shortens",
			tokenizer: uncasedWordPieceJSON, unknown: "[UNK]", text: "in Zürich",
			tokens: []string{"in", "zurich"}, labels: []int{outside, location}, want: []span{{3, 10}},
		},
		{
			name:      "WordPiece unknown word",
			tokenizer: uncasedWordPieceJSON, unknown: "[UNK]", text: "in Bern",
			tokens: []string{"in", "[UNK]"}, labels: []int{outside, location}, want: []span{{3, 7}},
		},
		{
			name:      "Metaspace",
			tokenizer: metaspaceJSON, unknown: "<unk>", text: "in Winterthur in Bern",
			tokens: []string{"▁in", "▁Winter", "thur", "▁in", "▁Bern"},
			labels: []int{outside, location, outside, outside, location}, want: []span{{2, 13}, {16, 21}},
		},
		{
			name:      "Metaspace with split words",
			tokenizer: metaspaceJSON, unknown: "<unk>", splitWords: true, text: "in Winterthur in Bern",
			tokens: []string{"▁in", "▁Winter", "thur", "▁in", "▁Bern"},
			labels: []int{outside, location, outside, outside, location}, want: []span{{2, 13}, {16, 21}},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			dir := t.TempDir()
			require.NoError(t, os.WriteFile(filepath.Join(dir, "tokenizer.json"), []byte(tt.tokenizer), 0o600))
			model := &backends.Model{Path: dir}
			require.NoError(t, backends.LoadTokenizer(fileutil.WithFileSystem(t.Context(), nil), model))
			p := &TokenClassificationPipeline{
				BasePipeline:        &backends.BasePipeline{Model: model},
				IDLabelMap:          map[int]string{outside: "O", location: "LOC"},
				AggregationStrategy: "FIRST",
				UnknownToken:        tt.unknown,
				IgnoreLabels:        []string{"O"},
				SplitWords:          tt.splitWords,
			}
			require.NoError(t, backends.AllInputTokens(p.BasePipeline))

			batch := backends.NewBatch(1)
			backends.TokenizeInputs(batch, model.Tokenizer, []string{tt.text})
			require.Equal(t, tt.tokens, batch.Input[0].Tokens)
			logits := make([][]float32, len(tt.labels))
			for i, label := range tt.labels {
				logits[i] = make([]float32, 2)
				logits[i][label] = 5
			}
			batch.OutputValues = []any{[][][]float32{logits}}

			out, err := p.postprocess(batch)
			require.NoError(t, err)
			var got []span
			for _, entity := range out.Entities[0] {
				got = append(got, span{entity.Start, entity.End})
			}
			assert.Equal(t, tt.want, got)
		})
	}
}
