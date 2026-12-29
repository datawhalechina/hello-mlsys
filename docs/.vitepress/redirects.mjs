// 2026-12 调整章节顺序前的网址。构建时在旧位置写入跳转页，保留查询参数与锚点。
import { mkdir, writeFile } from 'node:fs/promises'
import { existsSync } from 'node:fs'
import { dirname, join } from 'node:path'

// [旧路径, 新路径, 旧小节号前缀, 新小节号前缀]
const moved = [
  ['part1-modeling/chapter5/', 'part3-multi-gpu/chapter7/', '5', '7'],
  ['part1-modeling/chapter6/', 'part3-multi-gpu/chapter8/', '6', '8'],
  ['part1-modeling/chapter7/', 'part2-serving/chapter5/', '7', '5'],
  ['part1-modeling/chapter8/', 'part2-serving/chapter6/', '8', '6'],
  ['part2-ai-design/chapter9-1/', 'part2-serving/chapter6-1/', '9', '6-1'],
  ['part2-ai-design/chapter9-2/', 'part2-serving/chapter6-2/', '9', '6-2'],
  ['part2-ai-design/chapter9-3/', 'part3-multi-gpu/chapter8-1/', '9', '8-1'],
  ['part3-electives/', 'part4-electives/'],
  ['part1-modeling/chapter6/animation.html', 'part3-multi-gpu/chapter8/animation.html'],
  ['part1-modeling/chapter7/animation.html', 'part2-serving/chapter5/animation.html'],
  ['demos/chapter9-1/index.html', 'demos/chapter6-1/index.html'],
  ['demos/chapter9-2/index.html', 'demos/chapter6-2/index.html'],
]

export async function writeRedirects(outDir, base) {
  for (const [from, to, oldSection, newSection] of moved) {
    const target = join(outDir, to.endsWith('/') ? `${to}index.html` : to)
    if (!existsSync(target)) throw new Error(`redirect target missing: ${to}`)
    const url = `${base}${to}`
    // VitePress 的标题锚点形如 #_5-2-集合通信原语，换章后数字前缀也变了。
    const hash = oldSection
      ? `location.hash.replace(/^#_${oldSection}-(?=\\d)/, '#_${newSection}-')`
      : 'location.hash'
    const file = join(outDir, from.endsWith('/') ? `${from}index.html` : from)
    await mkdir(dirname(file), { recursive: true })
    await writeFile(file, `<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>页面已移动 | Hello MLSys</title>
<link rel="canonical" href="${url}">
<meta name="robots" content="noindex">
<script>location.replace(${JSON.stringify(url)} + location.search + ${hash})</script>
<noscript><meta http-equiv="refresh" content="0; url=${url}"></noscript>
</head>
<body><p>章节顺序已调整，请前往<a href="${url}">新页面</a>。</p></body>
</html>
`)
  }
}
