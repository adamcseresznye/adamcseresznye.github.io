import { mkdir, writeFile } from 'node:fs/promises'
import { dirname } from 'node:path'
import { fileURLToPath } from 'node:url'
import { fetchScholarStats } from '../src/lib/scholar.mjs'

const outputPath = fileURLToPath(new URL('../src/data/scholar-stats.json', import.meta.url))

const stats = await fetchScholarStats({ force: true })
await mkdir(dirname(outputPath), { recursive: true })
await writeFile(outputPath, JSON.stringify(stats, null, 2) + '\n')

console.log(
  `Saved Scholar stats: ${stats.metrics.citations.all} citations, h-index ${stats.metrics.hIndex.all}, i10-index ${stats.metrics.i10Index.all} (${stats.works.length} works)`,
)
