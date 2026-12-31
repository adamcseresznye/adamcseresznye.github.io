import { mkdir, writeFile } from 'node:fs/promises'
import { dirname } from 'node:path'
import { fileURLToPath } from 'node:url'
import { fetchOpenAlexStats } from '../src/lib/openalex.mjs'

const outputPath = fileURLToPath(new URL('../src/data/openalex-stats.json', import.meta.url))

const stats = await fetchOpenAlexStats({ force: true })
await mkdir(dirname(outputPath), { recursive: true })
await writeFile(outputPath, JSON.stringify(stats, null, 2) + '\n')

console.log(
  `Saved OpenAlex stats: ${stats.worksCount} works, ${stats.outputs.length} non-article outputs, ${stats.topics.length} topics`,
)
