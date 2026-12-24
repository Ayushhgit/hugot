package pipelines

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/knights-analytics/hugot/backends"
)

func TestZeroShotHypothesisTemplate(t *testing.T) {
	for _, tt := range []struct {
		name    string
		options []backends.PipelineOption[*ZeroShotClassificationPipeline]
		want    string
	}{
		{name: "default", want: "This example is fun."},
		{
			name:    "custom",
			options: []backends.PipelineOption[*ZeroShotClassificationPipeline]{WithHypothesisTemplate("The topic is {}.")},
			want:    "The topic is fun.",
		},
	} {
		t.Run(tt.name, func(t *testing.T) {
			config := backends.PipelineConfig[*ZeroShotClassificationPipeline]{
				Options: append(tt.options, WithLabels([]string{"fun"})),
			}
			p, err := NewZeroShotClassificationPipeline(t.Context(), config, &backends.Model{})
			require.NoError(t, err)
			pairs, sequences, err := createSequencePairs([]string{"text"}, p.Labels, p.HypothesisTemplate)
			require.NoError(t, err)
			assert.Equal(t, []string{"text"}, sequences)
			assert.Equal(t, [][][]string{{{"text", tt.want}}}, pairs)
		})
	}
}

func TestZeroShotHypothesisTemplateNeedsPlaceholder(t *testing.T) {
	p := &ZeroShotClassificationPipeline{Labels: []string{"fun", "dangerous"}, HypothesisTemplate: "This example is about something."}
	_, err := p.RunPipeline(t.Context(), []string{"text"})
	assert.ErrorContains(t, err, "must contain {}")
}
