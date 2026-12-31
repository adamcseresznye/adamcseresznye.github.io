export interface OpenAlexTopic {
  name: string
  count: number
}

export interface OpenAlexOutput {
  title: string
  type: string
  typeLabel: string
  year: number | null
  venue: string
  authors: string
  url: string
  doi: string | null
  isOpenAccess: boolean
  citations: number
}

export interface OpenAlexStats {
  profileUrl: string
  orcidUrl: string
  name: string
  fetchedAt: string
  worksCount: number
  citedByCount: number
  summaryStats: {
    hIndex: number
    i10Index: number
    twoYearMeanCitedness: number
  }
  topics: OpenAlexTopic[]
  outputs: OpenAlexOutput[]
}

export const OPENALEX_ORCID_URL: string
export const OPENALEX_PROFILE_URL: string
export function parseOpenAlexData(author: unknown, worksResponse: unknown): OpenAlexStats
export function fetchOpenAlexStats(options?: {
  maxAgeMs?: number
  timeoutMs?: number
  force?: boolean
}): Promise<OpenAlexStats>
