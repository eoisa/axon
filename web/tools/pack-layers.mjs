// Offline diagram. Build once from the same renderer used by the Studio.
import { createHash } from 'node:crypto'
import { readFileSync, readdirSync, writeFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { resolve } from 'node:path'
import { layerFile } from '../src/snapshot.mjs'

const web = fileURLToPath(new URL('../', import.meta.url))
const template = resolve(web, '../axon/static/layers.html')
const read = (name) => readFileSync(name, 'utf8')
const args = process.argv.slice(2)
if (args.length === 1 && args[0] === '--build') {
  for (const trace of [false, true]) {
    const { build } = await import('vite')
    const bundle = await build({
      root: web,
      configFile: false,
      publicDir: false,
      define: { 'process.env.NODE_ENV': JSON.stringify('production') },
      build: {
        lib: {
          entry: resolve(web, trace ? 'src/lab/Replay.tsx' : 'src/Layers.tsx'),
          name: trace ? 'AxonTrace' : 'AxonLayers',
          formats: ['iife'],
        },
        write: false,
        cssCodeSplit: false,
        assetsInlineLimit: 100000,
      },
    })
    const output = (Array.isArray(bundle) ? bundle : [bundle]).flatMap((b) => b.output)
    const js = output.find((f) => f.type === 'chunk')?.code
    const css = output.find((f) => f.fileName.endsWith('.css'))?.source
    if (!js || !css || output.length !== 2 || !css.includes('base64,') || /<\/script/i.test(js))
      throw Error('Expected only the viewer code and inline stylesheet')
    const mark = readFileSync(resolve(web, 'public/mark.svg')).toString('base64')
    const dir = resolve(web, 'public/licenses')
    const notices = readdirSync(dir)
      .filter((n) => n.endsWith('.txt') && !/\s\d+\.txt$/.test(n))
      .sort()
      .map((n) => read(resolve(dir, n)))
      .join('\n\n')
    const hash = createHash('sha256').update(js).digest('base64')
    const parts = [
      '<!doctype html><html lang="en"><head><meta charset="utf-8">',
      '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">',
      "<meta http-equiv=\"Content-Security-Policy\" content=\"default-src 'none'; img-src data:; font-src data:; style-src 'unsafe-inline'; script-src 'sha256-" +
        hash +
        "'; base-uri 'none'; form-action 'none'\">",
      trace ? '<title>Axon · Trace replay</title>' : '<title>Axon · 3D layer explorer</title>',
      '<link rel="icon" href="data:image/svg+xml;base64,' + mark + '">',
      '<style>' + css + '</style></head><body><div id="root"></div>',
      trace
        ? '<script id="axon-trace" type="application/json"><!--AXON_TRACE--></script>'
        : '<script id="axon-layers" type="application/json">[]</script>',
      '<script>' + js + '</script>',
      '<!-- Third-party notices\n' + notices.replaceAll('-->', '-- >') + '\n-->',
      '</body></html>',
    ]
    writeFileSync(trace ? resolve(web, '../axon/static/trace.html') : template, parts.join('\n'))
    console.log(trace ? 'Built the offline replay viewer.' : 'Built the offline layer viewer.')
  }
} else {
  const compare = args[0] === '--compare'
  const [out, ...files] = args.slice(compare ? 2 : 0)
  if (!out?.endsWith('.html') || !files.length)
    throw Error(
      'Usage: npm run layers -- [--compare blocks.json] output.html report.json [other-report.json ...]',
    )
  const content = layerFile(
    read(template),
    files.map((f) => JSON.parse(read(f))),
    compare ? JSON.parse(read(args[1])) : undefined,
  )
  writeFileSync(out, content, { flag: 'wx' })
  console.log('Saved ' + files.length + ' runs in ' + out)
}
