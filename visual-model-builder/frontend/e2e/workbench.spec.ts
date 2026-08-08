import { expect, test, type APIRequestContext, type Locator, type Page } from '@playwright/test';

import { createResidualCnnProject } from '../src/graph/projectTemplates';

const API_URL = 'http://127.0.0.1:8000';

async function openWorkbench(page: Page) {
  await page.goto('/');
  await expect(page.getByText('Visual Model Builder', { exact: true })).toBeVisible();
}

async function loadTemplate(page: Page, buttonName: string, projectName: string) {
  await openWorkbench(page);
  await page.getByRole('button', { name: buttonName, exact: true }).click();
  await expect(page.locator('.app-project-name')).toHaveText(projectName);
  await expect(page.locator('.app-global-errors')).toHaveCount(0, { timeout: 20_000 });
}

async function dragBy(page: Page, locator: Locator, deltaX: number, deltaY: number) {
  const box = await locator.boundingBox();
  expect(box).not.toBeNull();
  if (!box) return;
  const startX = box.x + box.width * 0.55;
  const startY = box.y + box.height * 0.45;
  await page.mouse.move(startX, startY);
  await page.mouse.down();
  await page.mouse.move(startX + deltaX, startY + deltaY, { steps: 10 });
  await page.mouse.up();
}

async function startBlockingTrainingJob(request: APIRequestContext) {
  const project = createResidualCnnProject();
  const trainer = project.nodes.find((node) => node.type === 'Trainer');
  if (!trainer) throw new Error('Residual CNN template is missing its Trainer node.');
  trainer.data.params.epochs = 1_000;

  const response = await request.post(`${API_URL}/training-jobs`, { data: { project } });
  expect(response.ok()).toBeTruthy();
  const job = await response.json() as { jobId: string };
  return job.jobId;
}

test('loads the Stage Stack template and navigates both compact levels', async ({ page }) => {
  await loadTemplate(page, 'Load Stage Stack Demo', 'Stage Stack Demo');

  const stageStack = page.locator('.stage-stack-node');
  await expect(stageStack).toHaveCount(1, { timeout: 20_000 });
  await expect(stageStack).toContainText('4 identical stages');

  await stageStack.getByRole('button', { name: 'Show first & last' }).click();
  await expect(page.locator('.canvas-wrapper')).not.toHaveAttribute('data-expanded-stage-stack-id', '');
  await expect(page.locator('.stage-summary-node:not(.stage-stack-node)')).toHaveCount(2);
  await expect(page.locator('.projection-gap-node')).toContainText('2 hidden');

  await page.locator('.stage-summary-node:not(.stage-stack-node)').first()
    .getByRole('button', { name: 'Show blocks' }).click();
  await expect(page.locator('.canvas-wrapper')).toHaveAttribute('data-module-view-level', 'blocks');
  await expect(page.locator('.block-stack-node')).toHaveCount(1);
  await expect(page.locator('.block-stack-node')).toContainText('BasicBlock ×2');
});

test('dragging the node after the final Stage leaves downstream nodes fixed', async ({ page }) => {
  await loadTemplate(page, 'Load Stage Stack Demo', 'Stage Stack Demo');
  await expect(page.locator('.stage-stack-node')).toHaveCount(1, { timeout: 20_000 });

  const pool = page.getByTestId('rf__node-StageStackDemo_AdaptiveAvgPool2d_1');
  const flatten = page.getByTestId('rf__node-StageStackDemo_Flatten_1');
  const linear = page.getByTestId('rf__node-StageStackDemo_Linear_1');
  const output = page.getByTestId('rf__node-StageStackDemo_Output_1');
  await expect(pool).toBeAttached();

  await page.getByRole('button', { name: 'Fit View' }).click();
  const beforePool = await pool.boundingBox();
  const beforeDownstream = await Promise.all([flatten.boundingBox(), linear.boundingBox(), output.boundingBox()]);
  expect(beforePool).not.toBeNull();
  expect(beforeDownstream.every(Boolean)).toBeTruthy();

  await dragBy(page, pool, -70, 12);

  const afterPool = await pool.boundingBox();
  const afterDownstream = await Promise.all([flatten.boundingBox(), linear.boundingBox(), output.boundingBox()]);
  expect(afterPool).not.toBeNull();
  expect((afterPool?.x ?? 0)).toBeLessThan((beforePool?.x ?? 0) - 20);
  for (let index = 0; index < beforeDownstream.length; index += 1) {
    expect(afterDownstream[index]).not.toBeNull();
    expect(Math.abs((afterDownstream[index]?.x ?? 0) - (beforeDownstream[index]?.x ?? 0))).toBeLessThan(2);
    expect(Math.abs((afterDownstream[index]?.y ?? 0) - (beforeDownstream[index]?.y ?? 0))).toBeLessThan(2);
  }
});

test('opens, verifies, and saves a module definition', async ({ page }) => {
  await loadTemplate(page, 'Load ResNet-18', 'ResNet-18');
  const firstStage = page.locator('.stage-summary-node:not(.stage-stack-node)').first();
  await expect(firstStage).toBeVisible({ timeout: 20_000 });
  await firstStage.click();
  await page.getByRole('button', { name: 'Edit definition' }).click();

  const dialog = page.getByRole('dialog', { name: 'Module definition editor' });
  await expect(dialog).toBeVisible();
  await expect(dialog.getByText('ModuleInput', { exact: true })).toBeVisible();
  await expect(dialog.getByText('ModuleOutput', { exact: true })).toBeVisible();
  await expect(dialog.getByText('ReLU', { exact: true }).first()).toBeVisible();
  expect(await dialog.locator('.react-flow__edge').count()).toBeGreaterThan(0);

  const nameInput = dialog.getByLabel('Name');
  await nameInput.fill('BasicBlock E2E');
  await dialog.getByRole('button', { name: 'Save definition' }).click();
  await expect(dialog).toHaveCount(0);
  await expect(page.getByRole('img', { name: 'BasicBlock E2E topology preview' })).toBeVisible();
});

test('generates executable-looking modular PyTorch code', async ({ page }) => {
  await loadTemplate(page, 'Load Residual CNN', 'Residual CNN Demo');
  await page.getByRole('button', { name: 'Generate Model Code' }).click();

  const code = page.locator('.code-panel-content code');
  await expect(code).toContainText('class Model', { timeout: 30_000 });
  await expect(code).toContainText('nn.Module');
  await expect(code).not.toContainText('Code generation failed');
});

test('cancels a queued training job from the workbench', async ({ page, request }) => {
  const blockerJobId = await startBlockingTrainingJob(request);
  try {
    await loadTemplate(page, 'Load Residual CNN', 'Residual CNN Demo');
    const runButton = page.getByRole('button', { name: 'Run', exact: true });
    await expect(runButton).toBeEnabled({ timeout: 20_000 });
    await runButton.click();

    const cancelButton = page.getByRole('button', { name: 'Cancel', exact: true });
    await expect(cancelButton).toBeEnabled({ timeout: 15_000 });
    await cancelButton.click();
    await expect(page.locator('.training-panel')).toContainText(/cancelled/i, { timeout: 20_000 });
  } finally {
    await request.post(`${API_URL}/training-jobs/${blockerJobId}/cancel`, { data: {} });
  }
});
