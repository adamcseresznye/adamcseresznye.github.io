import { parse } from 'node-html-parser'

export const SCHOLAR_USER_ID = '_9twzBwAAAAJ'
export const SCHOLAR_PROFILE_URL = `https://scholar.google.com/citations?user=${SCHOLAR_USER_ID}&hl=en`
const SCHOLAR_FETCH_URL = `${SCHOLAR_PROFILE_URL}&cstart=0&pagesize=100`
const USER_AGENT =
  'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36'

/**
 * Parse a Google Scholar profile page into the compact stats used on the site.
 * @param {string} html
 */
export function parseScholarHtml(html) {
  const root = parse(html)

  const table = root.querySelector('#gsc_rsb_st')
  if (!table) {
    throw new Error('Could not find the Scholar metrics table (profile blocked or markup changed)')
  }

  const headers = table.querySelectorAll('thead th').map((th) => th.textContent.trim())
  const sinceHeader = headers.find((h) => /^Since \d{4}$/.test(h))
  const sinceYear = sinceHeader
    ? Number(sinceHeader.replace(/\D/g, ''))
    : new Date().getUTCFullYear() - 5

  /** @type {{ all: number, since: number } | undefined} */
  let citations
  /** @type {{ all: number, since: number } | undefined} */
  let hIndex
  /** @type {{ all: number, since: number } | undefined} */
  let i10Index

  for (const tr of table.querySelectorAll('tbody tr')) {
    const label = tr.querySelector('.gsc_rsb_sc1')?.textContent.trim().toLowerCase() ?? ''
    const values = tr
      .querySelectorAll('.gsc_rsb_std')
      .map((td) => Number.parseInt(td.textContent.trim(), 10) || 0)
    const value = { all: values[0] ?? 0, since: values[1] ?? 0 }
    if (label.startsWith('citation')) citations = value
    else if (label.startsWith('h-index')) hIndex = value
    else if (label.startsWith('i10-index')) i10Index = value
  }

  if (!citations || !hIndex || !i10Index) {
    throw new Error('Could not parse Scholar metrics (citations, h-index, i10-index)')
  }

  const works = root
    .querySelectorAll('tr.gsc_a_tr')
    .map((tr) => {
      const link = tr.querySelector('a.gsc_a_at')
      if (!link) return null
      const title = link.textContent.replace(/\s+/g, ' ').trim()
      const href = link.getAttribute('href') ?? ''
      const url = href.startsWith('http')
        ? href
        : `https://scholar.google.com${href.replace(/&amp;/g, '&')}`
      const gray = tr
        .querySelectorAll('div.gs_gray')
        .map((d) => d.textContent.replace(/\s+/g, ' ').trim())
      const citationText = tr.querySelector('.gsc_a_ac')?.textContent.trim() ?? '0'
      const yearText = tr.querySelector('.gsc_a_h')?.textContent.trim() ?? ''
      // Scholar has no dedicated year cell in every layout, fall back to the
      // trailing year of the venue line (e.g. "Brain, behavior, and immunity 81, 545-559, 2019").
      const yearFromVenue = gray[1]?.match(/,\s*(\d{4})\s*$/)?.[1]
      const year = Number.parseInt(yearText || yearFromVenue || '', 10) || null
      const venue = (gray[1] ?? '').replace(/,\s*\d{4}\s*$/, '').trim()
      return {
        title,
        authors: gray[0] ?? '',
        venue,
        year,
        citations: Number.parseInt(citationText, 10) || 0,
        url,
      }
    })
    .filter(Boolean)

  const name = root.querySelector('#gsc_prf_in')?.textContent.trim() ?? ''

  return {
    profileUrl: SCHOLAR_PROFILE_URL,
    name,
    fetchedAt: new Date().toISOString(),
    sinceYear,
    metrics: { citations, hIndex, i10Index },
    works,
  }
}

/** @type {Awaited<ReturnType<typeof parseScholarHtml>> | null} */
let cache = null

/**
 * Fetch the Google Scholar profile and parse the stats.
 * Results are cached in memory for `maxAgeMs` so dev-server reloads don't hammer Scholar.
 */
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms))

export async function fetchScholarStats({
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
      const res = await fetch(SCHOLAR_FETCH_URL, {
        headers: {
          'User-Agent': USER_AGENT,
          'Accept-Language': 'en-US,en;q=0.9',
          Accept: 'text/html,application/xhtml+xml',
        },
        redirect: 'follow',
        signal: controller.signal,
      })
      if (!res.ok) {
        throw new Error(`Google Scholar responded with HTTP ${res.status}`)
      }
      const html = await res.text()
      if (!html.includes('gsc_rsb_st') && /captcha|unusual traffic|not a robot/i.test(html)) {
        throw new Error('Google Scholar returned a bot-check page')
      }
      const data = parseScholarHtml(html)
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
