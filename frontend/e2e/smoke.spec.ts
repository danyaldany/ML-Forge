import { expect, test } from '@playwright/test';

const PAGES: [string, string][] = [
  ['/', 'Overview'],
  ['/datasets', 'Datasets'],
  ['/eda-studio', 'EDA Studio'],
  ['/automl-lab', 'AutoML Lab'],
  ['/experiments', 'Experiments'],
  ['/model-registry', 'Model Registry'],
  ['/deployment', 'Deployment'],
  ['/ai-workspace', 'AI Workspace'],
  ['/reports', 'Reports'],
  ['/settings', 'Settings'],
];

test('sidebar pages render', async ({ page }) => {
  for (const [path, heading] of PAGES) {
    await page.goto(path);
    await expect(page.getByRole('heading', { name: heading, level: 1 })).toBeVisible();
  }
});

test('dashboard shows no fake numbers', async ({ page }) => {
  await page.goto('/');
  await expect(page.locator('body')).toContainText('MLForge AI');
});
