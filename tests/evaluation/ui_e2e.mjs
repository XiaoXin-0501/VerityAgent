/**
 * 前端端到端烟测：真实 Edge + 登录 + 对话 + 知识库页。
 *
 * 运行（不需要下载浏览器，使用本机 Edge）：
 *   npx -y -p playwright-core node tests/evaluation/ui_e2e.mjs
 *
 * 产物：tests/evaluation/artifacts/ui_e2e.json / ui_chat.png / ui_kb.png
 */
import { chromium } from 'playwright-core'
import fs from 'node:fs'
import path from 'node:path'

const BASE = process.env.UI_BASE || 'http://localhost:5173'
const OUT = path.resolve('tests/evaluation/artifacts')
fs.mkdirSync(OUT, { recursive: true })

const result = {
  base: BASE,
  steps: [],
  console_errors: [],
  passed: false,
}

function step(name, ok, detail) {
  result.steps.push({ name, ok, detail, at: new Date().toISOString() })
  console.log(`[${ok ? 'PASS' : 'FAIL'}] ${name} :: ${JSON.stringify(detail || {}).slice(0, 400)}`)
}

const browser = await chromium.launch({ channel: 'msedge', headless: true })
const page = await browser.newPage({ viewport: { width: 1440, height: 900 }, locale: 'zh-CN' })
page.on('console', (msg) => {
  if (msg.type() === 'error') result.console_errors.push(msg.text())
})
page.on('pageerror', (err) => result.console_errors.push(String(err)))

try {
  await page.goto(`${BASE}/login`, { waitUntil: 'networkidle', timeout: 60000 })
  await page.screenshot({ path: path.join(OUT, 'ui_login.png') })
  step('登录页加载', (await page.title()).includes('VerityAgent'), { title: await page.title() })

  await page.getByPlaceholder('请输入用户名').fill('xiaoxin')
  await page.getByPlaceholder('请输入密码').fill('123456')
  await page.getByRole('button', { name: /登\s*录/ }).click()
  await page.waitForURL((url) => !url.pathname.startsWith('/login'), { timeout: 30000 })
  step('管理员登录成功', true, { url: page.url() })

  await page.waitForTimeout(2000)
  const textarea = page.locator('textarea').first()
  await textarea.waitFor({ state: 'visible', timeout: 30000 })
  await textarea.fill('猫甲亢使用甲巯咪唑的起始剂量是多少？')
  await textarea.press('Enter')
  step('发送对话消息', true, {})

  const started = Date.now()
  await page.waitForFunction(
    () => document.body.innerText.includes('2.5 mg') || document.body.innerText.includes('2.5mg'),
    { timeout: 120000 },
  )
  const answerMs = Date.now() - started
  await page.screenshot({ path: path.join(OUT, 'ui_chat.png') })
  step('流式回答渲染（含 2.5 mg）', true, { answerMs })

  await page.goto(`${BASE}/knowledge-bases`, { waitUntil: 'networkidle', timeout: 60000 })
  await page.waitForTimeout(2500)
  const body = await page.locator('body').innerText()
  const hasKb = body.includes('宠物药品手册') && body.includes('宠物临床案例')
  const hasDoc = body.includes('中国兽药典') || body.includes('药-01')
  await page.screenshot({ path: path.join(OUT, 'ui_kb.png') })
  step('知识库管理页渲染', hasKb && hasDoc, { hasKb, hasDoc })

  result.passed = result.steps.every((s) => s.ok) && result.console_errors.length === 0
} catch (err) {
  step('UI 端到端异常', false, { error: String(err) })
  try {
    await page.screenshot({ path: path.join(OUT, 'ui_error.png') })
  } catch {}
} finally {
  await browser.close()
}

fs.writeFileSync(path.join(OUT, 'ui_e2e.json'), JSON.stringify(result, null, 2))
console.log(JSON.stringify({ passed: result.passed, steps: result.steps, console_errors: result.console_errors }, null, 2))
process.exit(result.passed ? 0 : 1)
