export const OPENALEX_ORCID_URL = 'https://orcid.org/0000-0002-8340-2771'
export const OPENALEX_PROFILE_URL = 'https://openalex.org/authors/A5064657467'

const USER_AGENT = 'adamcseresznye.github.io (mailto:acseresznye@outlook.com)'
const WORKS_SELECT =
  'id,doi,title,display_name,type,publication_year,primary_location,authorships,open_access,cited_by_count'

function getWorkUrl(work) {
  if (work.doi) return work.doi
  if (work.id) return work.id
  return OPENALEX_PROFILE_URL
}

function cleanVenue(name) {
  const venue = (name ?? '').replace(/\s*\([^)]*\)\s*$/, '').trim()
  // OpenAlex sometimes uses an institutional repository/bibliography as the
  // "venue" (e.g. "Ghent University Academic Bibliography"). Those aren't real
  // publication venues, so drop them.
  if (/academic bibliography|research explorer|institutional repository/i.test(venue)) {
    return ''
  }
  return venue
}

function normalizeType(type) {
  if (!type) return 'Other'
  const labels = {
    software: 'Software',
    preprint: 'Preprint',
    'conference-paper': 'Conference paper',
    dataset: 'Dataset',
    'book-chapter': 'Book chapter',
  }
  return (
    labels[type] ??
    type
      .split('-')
      .map((word) => word.charAt(0).toUpperCase() + word.slice(1))
      .join(' ')
  )
}

export function parseOpenAlexData(author, worksResponse) {
  if (!author || !author.id) {
    throw new Error('Could not parse OpenAlex author record')
  }
  const works = Array.isArray(worksResponse.results) ? worksResponse.results : []

  const topics = (author.topics ?? [])
    .slice(0, 6)
    .map((topic) => ({
      name: topic.display_name,
      count: topic.count ?? 0,
    }))

  const outputs = works
    .filter((work) => work.type !== 'article')
    .map((work) => ({
      title: work.display_name ?? work.title ?? '',
      type: work.type ?? 'other',
      typeLabel: normalizeType(work.type),
      year: work.publication_year ?? null,
      venue: cleanVenue(work.primary_location?.source?.display_name),
      authors: (work.authorships ?? [])
        .map((authorship) => authorship.author?.display_name)
        .filter(Boolean)
        .join(', '),
      url: getWorkUrl(work),
      doi: work.doi ?? null,
      isOpenAccess: Boolean(work.open_access?.is_oa),
      citations: work.cited_by_count ?? 0,
    }))
    .sort((a, b) => (b.year ?? 0) - (a.year ?? 0))

  return {
    profileUrl: OPENALEX_PROFILE_URL,
    orcidUrl: OPENALEX_ORCID_URL,
    name: author.display_name ?? '',
    fetchedAt: new Date().toISOString(),
    worksCount: worksResponse.meta?.count ?? works.length,
    citedByCount: author.cited_by_count ?? 0,
    summaryStats: {
      hIndex: author.summary_stats?.h_index ?? 0,
      i10Index: author.summary_stats?.i10_index ?? 0,
      twoYearMeanCitedness: author.summary_stats?.['2yr_mean_citedness'] ?? 0,
    },
    topics,
    outputs,
  }
}

let cache = null

async function fetchJson(url, signal) {
  const res = await fetch(url, {
    headers: {
      'User-Agent': USER_AGENT,
      Accept: 'application/json',
    },
    signal,
  })
  if (!res.ok) {
    throw new Error(`OpenAlex responded with HTTP ${res.status}`)
  }
  return res.json()
}

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms))

export async function fetchOpenAlexStats({
  maxAgeMs = 6 * 60 * 60 * 1000,
  timeoutMs = 15000,
  force = false,
  retries = 3,
} = {}) {
  if (!force && cache && Date.now() - new Date(cache.fetchedAt).getTime() < maxAgeMs) {
    return cache
  }

  let lastError
  for (let attempt = 1; attempt <= retries; attempt++) {
    const controller = new AbortController()
    const timer = setTimeout(() => controller.abort(), timeoutMs)
    try {
      const author = await fetchJson(
        `https://api.openalex.org/authors/${OPENALEX_ORCID_URL}`,
        controller.signal,
      )
      const authorId = String(author.id || '').split('/').pop()
      if (!authorId) throw new Error('OpenAlex author ID missing')
      const works = await fetchJson(
        `https://api.openalex.org/works?filter=author.id:${authorId}&per-page=100&sort=publication_year:desc&select=${WORKS_SELECT}`,
        controller.signal,
      )
      const data = parseOpenAlexData(author, works)
      cache = data
      return data
    } catch (error) {
      lastError = error
      if (attempt < retries) {
        await sleep(attempt * 2000)
      }
    } finally {
      clearTimeout(timer)
    }
  }
  throw lastError
}
