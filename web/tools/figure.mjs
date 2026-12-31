// Bundle the Studio's actual camera and rendering code in an isolated report figure.
import { build } from 'vite'
import { writeFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { resolve } from 'node:path'

const web = fileURLToPath(new URL('../', import.meta.url))
const [target] = process.argv.slice(2)
if (!target?.endsWith('.js')) throw Error('Provide a destination JavaScript file.')
const bundle = await build({
  root: web,
  configFile: false,
  publicDir: false,
  define: { 'process.env.NODE_ENV': JSON.stringify('production') },
  build: {
    lib: { entry: resolve(web, 'src/ReportNetwork.tsx'), name: 'AxonNetwork', formats: ['iife'] },
    write: false,
    cssCodeSplit: false,
    assetsInlineLimit: 100000,
  },
})
const output = (Array.isArray(bundle) ? bundle : [bundle]).flatMap((b) => b.output)
const js = output.find((f) => f.type === 'chunk')?.code
const styles = output.find((f) => f.fileName.endsWith('.css'))?.source
if (!js || !styles || output.length !== 2 || !js.includes('"__AXON_FIGURE_CSS__"'))
  throw Error('Expected only the viewer code and stylesheet.')
// Fonts are already included in the containing document.
const scoped = styles.replace(/@font-face\s*\{[^}]*\}/g, '').replaceAll(':root', ':host')
const script = js.replace('"__AXON_FIGURE_CSS__"', () => JSON.stringify(scoped))
if (/<\/script/i.test(script) || scoped.includes('base64,'))
  throw Error('Unexpected resource in layer figure')
writeFileSync(target, script, { flag: 'wx' })
