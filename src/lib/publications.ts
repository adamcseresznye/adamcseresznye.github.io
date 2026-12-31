import type { ScholarStats } from './scholar.mjs'
import type { OpenAlexStats } from './openalex.mjs'

export interface UnifiedPublication {
  title: string
  authors: string
  venue: string
  year: number | null
  citations: number
  url: string
  typeLabel?: string
  source: 'scholar' | 'openalex'
}

function titleTokens(value: string): Set<string> {
  return new Set(
    value
      .toLowerCase()
      .normalize('NFKD')
      .replace(/[^a-z0-9 ]/g, ' ')
      .split(/\s+/)
      .filter((token) => token.length > 1),
  )
}

function titleSimilarity(a: string, b: string): number {
  const tokensA = titleTokens(a)
  const tokensB = titleTokens(b)
  if (tokensA.size === 0 || tokensB.size === 0) return 0
  let shared = 0
  for (const token of tokensA) {
    if (tokensB.has(token)) shared++
  }
  return shared / Math.max(tokensA.size, tokensB.size)
}

/**
 * Merge the Google Scholar works with OpenAlex non-article outputs:
 * - Scholar entries that also exist in OpenAlex as a preprint / conference
 *   paper / software get that type label (and missing metadata filled in).
 * - OpenAlex outputs not present in Scholar (e.g. the Chromascope software
 *   record) are appended.
 */
export function mergePublications(
  scholar: ScholarStats,
  openAlex: OpenAlexStats,
): UnifiedPublication[] {
  const openAlexOutputs = openAlex.outputs ?? []
  const matchedOpenAlex = new Set<number>()

  const merged: UnifiedPublication[] = scholar.works.map((work) => {
    let bestIndex = -1
    let bestScore = 0
    openAlexOutputs.forEach((output, index) => {
      if (matchedOpenAlex.has(index)) return
      const score = titleSimilarity(work.title, output.title)
      if (score > bestScore) {
        bestScore = score
        bestIndex = index
      }
    })

    if (bestIndex >= 0 && bestScore >= 0.7) {
      matchedOpenAlex.add(bestIndex)
      const output = openAlexOutputs[bestIndex]
      return {
        title: work.title,
        authors: work.authors || output.authors,
        venue: work.venue || output.venue,
        year: work.year ?? output.year,
        citations: work.citations,
        url: work.url,
        typeLabel: output.typeLabel,
        source: 'scholar',
      }
    }

    return {
      title: work.title,
      authors: work.authors,
      venue: work.venue,
      year: work.year,
      citations: work.citations,
      url: work.url,
      source: 'scholar',
    }
  })

  openAlexOutputs.forEach((output, index) => {
    if (matchedOpenAlex.has(index)) return
    merged.push({
      title: output.title,
      authors: output.authors,
      venue: output.venue,
      year: output.year,
      citations: output.citations,
      url: output.url,
      typeLabel: output.typeLabel,
      source: 'openalex',
    })
  })

  return merged
}
