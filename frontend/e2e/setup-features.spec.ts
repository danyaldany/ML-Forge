import { expect, test } from '@playwright/test';
import { join } from 'path';

const SAMPLE = join(__dirname, '..', '..', 'data', 'samples', 'churn_sample.csv');
const SHOTS = join(__dirname, '..', '..', 'docs', 'setup-features');

// Setup features (19 Nov 2026): version display v1.1.1, Gemini AI Workspace
// explain-my-data (honest no-key path), PDF report download, Docker
// one-command setup (compose validated by YAML parse — no Docker here).
// Runs against a FRESH backend (see TESTING_GUIDE.md) and cleans up its
// dataset + project at the end.

test('Version v1.1.1 in sidebar + Settings, explain-my-data, PDF button', async ({ page }) => {
  test.setTimeout(120000);
  // Upload the churn sample via the Datasets page.
  await page.goto('/datasets');
  await page.setInputFiles('input[type="file"]', SAMPLE);
  await expect(page.getByText(/Uploaded: churn_sample.csv/)).toBeVisible();

  // 1) Version — sidebar footer + Settings section read it from /health.
  // (Sidebar label is the exact string; the Settings card has the longer
  // "v1.1.1 — model charts…" text, so the two assertions cannot collide.)
  await expect(page.getByText('MLForge AI v1.1.1', { exact: true })).toBeVisible();
  await page.goto('/settings');
  await expect(page.getByText(/v1\.1\.0 — model charts, smart features/)).toBeVisible();
  await expect(page.getByText('Gemini API key:')).toBeVisible();
  await expect(page.getByText('not set')).toBeVisible();
  await page.screenshot({ path: join(SHOTS, 'settings-dark.png'), fullPage: true });

  // 2) AI Workspace — Explain my data: real summary + honest no-key notice.
  await page.goto('/ai-workspace');
  await expect(page.getByRole('button', { name: 'Explain my data' })).toBeEnabled({ timeout: 15000 });
  await page.getByRole('button', { name: 'Explain my data' }).click();
  await expect(page.getByText(/122 rows/).first()).toBeVisible({ timeout: 15000 });
  // "Next step:" also appears inside the summary text — exact:true picks
  // only the standalone label element.
  await expect(page.getByText('Next step:', { exact: true })).toBeVisible();
  await expect(page.getByText(/Gemini API key is not set/)).toBeVisible();
  await page.screenshot({ path: join(SHOTS, 'ai-workspace-dark.png'), fullPage: true });

  // 3) Reports — PDF download button next to the Markdown download.
  await page.goto('/reports');
  await page.getByRole('button', { name: 'churn_sample.csv' }).click();
  await expect(page.getByRole('heading', { name: /EDA Report/ })).toBeVisible({ timeout: 15000 });
  const pdfLink = page.getByRole('link', { name: 'Download PDF' });
  await expect(pdfLink).toBeVisible();
  await expect(pdfLink).toHaveAttribute('href', /report\.pdf$/);
});

test('Settings + AI Workspace in light theme', async ({ page }) => {
  test.setTimeout(120000);
  // localStorage needs a real page first (about:blank denies access).
  await page.goto('/settings');
  await page.evaluate(() => localStorage.setItem('mlforge-theme', 'light'));
  await page.goto('/settings');
  await expect(page.getByText(/v1\.1\.0 — model charts, smart features/)).toBeVisible({ timeout: 15000 });
  await page.screenshot({ path: join(SHOTS, 'settings-light.png'), fullPage: true });
  await page.goto('/ai-workspace');
  await expect(page.getByRole('button', { name: 'Explain my data' })).toBeEnabled({ timeout: 15000 });
  await page.getByRole('button', { name: 'Explain my data' }).click();
  await expect(page.getByText(/122 rows/).first()).toBeVisible({ timeout: 15000 });
  await page.screenshot({ path: join(SHOTS, 'ai-workspace-light.png'), fullPage: true });

  // Cleanup: delete the dataset, then the auto-created Default Project,
  // so the next spec file starts from a clean backend. Delete is two
  // clicks: trash icon first, then the confirm button.
  await page.goto('/datasets');
  await page.getByLabel('Delete dataset churn_sample.csv').click();
  await page.getByRole('button', { name: 'Delete dataset', exact: true }).click();
  await expect(page.getByText('Dataset deleted')).toBeVisible();
  await page.goto('/');
  await expect(page.getByRole('link', { name: 'Default Project' })).toBeVisible({ timeout: 8000 });
  await page.getByLabel('Delete project Default Project').click();
  await page.getByRole('button', { name: 'Delete project', exact: true }).click();
  await expect(page.getByText('Project deleted')).toBeVisible();
});
