import axios from 'axios'

export const API_BASE_URL =
  import.meta.env.VITE_API_URL || 'http://localhost:8001'

const api = axios.create({
  baseURL: API_BASE_URL,
  timeout: 60000,
})

export async function getHealthStatus() {
  const { data } = await api.get('/api/health')
  return data
}

export async function uploadMeetingAudio(formData) {
  const { data } = await api.post('/api/upload', formData, {
    headers: { 'Content-Type': 'multipart/form-data' },
  })
  return data
}

export async function retranscribeMeeting(meetingId, payload) {
  const { data } = await api.post(`/api/meetings/${meetingId}/retranscribe`, payload)
  return data
}

export async function getJobStatus(jobId) {
  const { data } = await api.get(`/api/jobs/${jobId}`)
  return data
}

export async function cancelJob(jobId) {
  const { data } = await api.post(`/api/jobs/${jobId}/cancel`)
  return data
}

export async function listMeetings() {
  const { data } = await api.get('/api/meetings')
  return data.meetings || []
}

export async function getMeetingDetail(meetingId) {
  const { data } = await api.get(`/api/meetings/${meetingId}`)
  return data
}

export async function updateReferenceSummary(meetingId, referenceSummary) {
  const { data } = await api.put(`/api/meetings/${meetingId}/reference-summary`, {
    reference_summary: referenceSummary,
  })
  return data
}

export async function updateSpeakerNames(meetingId, speakerNames) {
  const { data } = await api.put(`/api/meetings/${meetingId}/speakers`, {
    speaker_names: speakerNames,
  })
  return data
}

export async function deleteMeeting(meetingId) {
  const { data } = await api.delete(`/api/meetings/${meetingId}`)
  return data
}

export function getExportUrl(meetingId, format, reportType = 'mom', options = {}) {
  const params = new URLSearchParams({
    format,
    report_type: reportType,
  })
  params.set('tz_offset_minutes', String(new Date().getTimezoneOffset()))
  try {
    const tzPart = new Date()
      .toLocaleTimeString('en-US', { timeZoneName: 'short' })
      .split(' ')
      .pop()
    if (tzPart) params.set('tz_label', tzPart)
  } catch {
    // fallback handled on server
  }
  if (reportType === 'mom') {
    if (options.includeTranscript) params.set('include_transcript', 'true')
    if (options.includeTechnicalDetails) params.set('include_technical_details', 'true')
  }
  return `${API_BASE_URL}/api/meetings/${meetingId}/export?${params.toString()}`
}

export async function getRagStatus() {
  const { data } = await api.get('/api/rag/status')
  return data
}

export async function indexExistingMeetings() {
  const { data } = await api.post('/api/rag/index')
  return data
}

export async function askMeetings(question, meetingId = null, signal = undefined) {
  const { data } = await api.post(
    '/api/ask',
    {
      question,
      meeting_id: meetingId || null,
    },
    signal ? { signal } : undefined
  )
  return data
}

export default api
