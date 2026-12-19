export const SUMMARIZATION_METHODS = [
  {
    value: 'llm',
    title: 'LLM (Groq)',
    optionLabel: 'LLM (Groq) - Best quality',
    shortLabel: 'LLM (Groq)',
    description: 'Cloud synthesis with decisions & action items (all languages)',
    badgeText: 'Best quality',
    badgeVariant: 'teal',
  },
  {
    value: 'bart',
    title: 'BART',
    optionLabel: 'BART - Local abstractive',
    shortLabel: 'BART (Abstractive)',
    description: 'Local dialogue transformer summary (English only)',
    badgeText: 'Local',
    badgeVariant: 'navy',
  },
  {
    value: 'mt5',
    title: 'mT5 Multilingual - Local',
    optionLabel: 'mT5 Multilingual - Local',
    shortLabel: 'mT5 Multilingual',
    description: 'Local multilingual transformer (Hindi, Urdu, English & global)',
    badgeText: 'Multilingual',
    badgeVariant: 'default',
  },
  {
    value: 'extractive',
    title: 'Extractive (TextRank)',
    optionLabel: 'Extractive (TextRank) - Fast',
    shortLabel: 'Extractive (TextRank)',
    description: 'Multilingual semantic TextRank sentence ranking',
    badgeText: 'Fastest',
    badgeVariant: 'slate',
  },
]

export function getMethodMeta(method) {
  const key = (method || 'llm').toLowerCase()
  return (
    SUMMARIZATION_METHODS.find((m) => m.value === key) ||
    SUMMARIZATION_METHODS[0]
  )
}
