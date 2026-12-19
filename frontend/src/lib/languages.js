export const LANGUAGE_GROUPS = [
  {
    label: 'Recommended',
    options: [
      { value: 'auto', label: 'Auto-detect', hint: 'Detect spoken language across multiple segments' },
    ],
  },
  {
    label: 'Indian & Common Languages',
    options: [
      { value: 'en', label: 'English (en)' },
      { value: 'hi', label: 'Hindi (hi)', hint: 'Devanagari script' },
      { value: 'ur', label: 'Urdu (ur)', hint: 'Right-to-left Arabic script' },
      { value: 'mr', label: 'Marathi (mr)', hint: 'Devanagari script' },
      { value: 'ta', label: 'Tamil (ta)' },
      { value: 'te', label: 'Telugu (te)' },
      { value: 'bn', label: 'Bengali (bn)' },
      { value: 'es', label: 'Spanish (es)' },
      { value: 'fr', label: 'French (fr)' },
      { value: 'de', label: 'German (de)' },
    ],
  },
  {
    label: 'Other Languages',
    options: [
      { value: 'ar', label: 'Arabic (ar)' },
      { value: 'pt', label: 'Portuguese (pt)' },
      { value: 'it', label: 'Italian (it)' },
      { value: 'ja', label: 'Japanese (ja)' },
      { value: 'ko', label: 'Korean (ko)' },
      { value: 'zh', label: 'Chinese (zh)' },
      { value: 'ru', label: 'Russian (ru)' },
    ],
  },
]

export const RERUN_LANGUAGE_GROUPS = LANGUAGE_GROUPS.filter(
  (g) => g.label !== 'Recommended'
)

export const OUTPUT_LANGUAGE_OPTIONS = [
  {
    value: 'same',
    label: 'Same as audio',
    hint: "Write summary in the transcript's language",
    isDefault: true,
  },
  {
    value: 'en',
    label: 'English',
    hint: 'Translate summary & action items into English',
  },
]

const LANGUAGE_NAME_MAP = {
  auto: 'Auto-detect',
  en: 'English',
  hi: 'Hindi',
  ur: 'Urdu',
  mr: 'Marathi',
  ta: 'Tamil',
  te: 'Telugu',
  bn: 'Bengali',
  es: 'Spanish',
  fr: 'French',
  de: 'German',
  ar: 'Arabic',
  pt: 'Portuguese',
  it: 'Italian',
  ja: 'Japanese',
  ko: 'Korean',
  zh: 'Chinese',
  ru: 'Russian',
}

const RTL_SCRIPT_RE = /[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF\u0590-\u05FF]/

export function getLanguageName(code) {
  if (!code) return 'Unknown'
  const clean = String(code).trim().toLowerCase()
  return LANGUAGE_NAME_MAP[clean] || clean.toUpperCase()
}

export function isNonEnglishLanguage(code) {
  const clean = String(code || '').trim().toLowerCase()
  return Boolean(clean && clean !== 'auto' && clean !== 'en')
}

export function getTextDir(text, languageCode = '') {
  const str = String(text || '').trim()
  if (RTL_SCRIPT_RE.test(str)) {
    return 'rtl'
  }
  const cleanLang = String(languageCode || '').trim().toLowerCase()
  if ((cleanLang === 'ur' || cleanLang === 'ar') && str && !/^[\x00-\x7F\s]+$/.test(str)) {
    return 'rtl'
  }
  return 'ltr'
}
