export interface ScholarMetric {
  all: number
  since: number
}

export interface ScholarWork {
  title: string
  authors: string
  venue: string
  year: number | null
  citations: number
  url: string
}

export interface ScholarStats {
  profileUrl: string
  name: string
  fetchedAt: string
  sinceYear: number
  metrics: {
    citations: ScholarMetric
    hIndex: ScholarMetric
    i10Index: ScholarMetric
  }
  works: ScholarWork[]
}

export const SCHOLAR_USER_ID: string
export const SCHOLAR_PROFILE_URL: string
export function parseScholarHtml(html: string): ScholarStats
export function fetchScholarStats(options?: {
  maxAgeMs?: number
  timeoutMs?: number
  force?: boolean
  retries?: number
}): Promise<ScholarStats>
