/**
 * 前端端到端烟测：真实 Edge + 登录 + 对话 + 知识库页。
 *
 * 运行：
 *   NODE_PATH=<temp>/node_modules node tests/evaluation/ui_e2e.cjs
 * 或直接把 PLAYWRIGHT_CORE 指向 playwright-core 目录。
 */
const { chromium } = require(process.env.PLAYWRIGHT_CORE || 'playwright-core')
const fs = require('node:fs')
const path = require('node:path')

const BASE = process.env.UI_BASE || 'http://localhost:5173'
const OUT = path.resolve('tests/evaluation/artifacts')
fs.mkdirSync(OUT, { recursive: true })

const result = { base: BASE, steps: [], console_errors: [], passed: false }

function step(name, ok, detail) {
  result.steps.push({ name, ok, detail, at: new Date().toISOString() })
  console.log(`[${ok ? 'PASS' : 'FAIL'}] ${name} :: ${JSON.stringify(detail || {}).slice(0, 400)}`)
}

;(async () => {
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
    // 新建会话，避免首页自动恢复的旧会话内容造成误判
    await page.getByText('新建对话', { exact: true }).first().click()
    await page.waitForSelector('text=开始新的对话', { timeout: 15000 })
    step('新建对话', true, { url: page.url() })

    const textarea = page.locator('textarea').first()
    await textarea.waitFor({ state: 'visible', timeout: 30000 })
    await textarea.fill('猫甲亢使用甲巯咪唑的起始剂量是多少？')
    await textarea.press('Enter')
    step('发送对话消息', true, {})

    const started = Date.now()
    await page.waitForFunction(
      () => {
        const bodies = Array.from(document.querySelectorAll('.message__body .markdown-body'))
        const last = bodies[bodies.length - 1]
        return Boolean(last && last.textContent && last.textContent.includes('2.5 mg'))
      },
      { timeout: 120000 },
    )
    // 等待流式结束（不再有 streaming 标记）
    await page.waitForFunction(
      () => !document.querySelector('.message--streaming'),
      { timeout: 120000 },
    )
    const answerMs = Date.now() - started
    await page.screenshot({ path: path.join(OUT, 'ui_chat.png') })
    const lastAnswer = await page
      .locator('.message__body .markdown-body')
      .last()
      .innerText()
    step('流式回答渲染（含 2.5 mg）', lastAnswer.includes('2.5 mg'), {
      answerMs,
      answerChars: lastAnswer.length,
      preview: lastAnswer.slice(0, 120),
    })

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
})()
