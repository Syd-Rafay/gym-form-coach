// frontend/test_stage_mapping.mjs
// Test SSE stage mapping from backend event names to frontend checklist stages.

import { createServer } from 'vite';

// Real backend progress events emitted by src/api/server.py and analyze_video.py
const BACKEND_SSE_EVENTS = [
  { type: 'progress', stage: 'started', percent: 0 },
  { type: 'progress', stage: 'extraction_done', percent: 50 },
  { type: 'progress', stage: 'filtering_done', percent: 75 },
  { type: 'progress', stage: 'predicting', percent: 90 },
  { type: 'progress', stage: 'done', percent: 100 },
];

// Expected checklist progression that ProcessingScreen.tsx expects
const EXPECTED_CHECKLIST_SEQUENCE = [
  'started',
  'extraction',
  'filtering',
  'predicting',
  'done',
];

// The stages known and recognized by ProcessingScreen checklist
const VALID_CHECKLIST_STAGES = new Set(['started', 'extraction', 'filtering', 'predicting', 'done']);

async function runTest() {
  console.log('================================================================');
  console.log('TEST: SSE Stage Name Mapping (Backend Events -> Frontend Client)');
  console.log('================================================================\n');

  // Set up mock window and FormData if not present
  globalThis.window = { location: { search: '' } };

  // Create stream from backend SSE events
  const sseBody = [
    ...BACKEND_SSE_EVENTS.map(evt => `data: ${JSON.stringify(evt)}\n\n`),
    `data: ${JSON.stringify({
      type: 'result',
      data: {
        schema_version: 1,
        status: 'ok',
        video_filename: 'without_weights.mov',
        scope_note: 'test',
        rows: [],
        summary: { n_rows: 0, class_counts: {}, class_fractions: {} },
        warnings: [],
      },
    })}\n\n`,
  ].join('');

  // Mock global fetch to stream the SSE body
  globalThis.fetch = async () => {
    const encoder = new TextEncoder();
    const stream = new ReadableStream({
      start(controller) {
        controller.enqueue(encoder.encode(sseBody));
        controller.close();
      },
    });
    return new Response(stream, {
      status: 200,
      headers: { 'Content-Type': 'text/event-stream' },
    });
  };

  // Load client.ts via Vite
  const viteServer = await createServer({
    server: { middlewareMode: true },
  });
  const client = await viteServer.ssrLoadModule('./src/api/client.ts');

  const observedStages = [];
  const dummyFile = { name: 'without_weights.mov' };

  console.log('1. Feeding real backend SSE events:');
  BACKEND_SSE_EVENTS.forEach(e => console.log(`   * Backend emitted: stage="${e.stage}" (${e.percent}%)`));
  console.log('\n2. Running client.analyzeVideo()...');

  await client.analyzeVideo(dummyFile, (stage) => {
    observedStages.push(stage);
  });

  await viteServer.close();

  console.log('\n3. All raw stages emitted to onStageChange:');
  observedStages.forEach((s, idx) => {
    const isValid = VALID_CHECKLIST_STAGES.has(s);
    console.log(`   [${idx}] "${s}" ${isValid ? '(VALID ProcessingScreen stage)' : '(INVALID: UNKNOWN to ProcessingScreen!)'}`);
  });

  // Deduplicate consecutive identical stages to see the real checklist progression
  const uniqueStages = observedStages.filter((s, i) => i === 0 || s !== observedStages[i - 1]);
  console.log('\n4. Resulting unique checklist progression:');
  console.log(`   Observed: [${uniqueStages.map(s => `"${s}"`).join(' -> ')}]`);
  console.log(`   Expected: [${EXPECTED_CHECKLIST_SEQUENCE.map(s => `"${s}"`).join(' -> ')}]`);

  console.log('\n----------------------------------------------------------------');
  console.log('STAGE PROGRESSION ASSERTIONS:');
  console.log('----------------------------------------------------------------');

  const failures = [];

  // Check 1: Ensure no invalid backend stage names leak through
  const invalidStages = observedStages.filter(s => !VALID_CHECKLIST_STAGES.has(s));
  if (invalidStages.length > 0) {
    const msg = `FAIL: Unmapped backend stage names leaked to onStageChange: ${JSON.stringify(invalidStages)}. ProcessingScreen checklist has no icons/state for these!`;
    console.log(`❌ ${msg}`);
    failures.push(msg);
  } else {
    console.log(`✅ PASS: All emitted stages are valid ProcessingScreen stages`);
  }

  // Check 2: Verify the unique checklist progression matches expected
  if (JSON.stringify(uniqueStages) !== JSON.stringify(EXPECTED_CHECKLIST_SEQUENCE)) {
    const msg = `FAIL: Checklist progression mismatch!\n   Expected: ${JSON.stringify(EXPECTED_CHECKLIST_SEQUENCE)}\n   Actual:   ${JSON.stringify(uniqueStages)}`;
    console.log(`❌ ${msg}`);
    failures.push(msg);
  } else {
    console.log(`✅ PASS: Checklist advances in correct order: ${JSON.stringify(uniqueStages)}`);
  }

  // Check 3: Check helper function if present
  console.log('\n----------------------------------------------------------------');
  console.log('MOCK FIXTURE STAGE COMPATIBILITY ASSERTIONS:');
  console.log('----------------------------------------------------------------');
  if (typeof client.normalizeProcessingStage === 'function') {
    const mappings = [
      ['started', 'started'],
      ['extraction_done', 'extraction'],
      ['extraction', 'extraction'],
      ['filtering_done', 'filtering'],
      ['filtering', 'filtering'],
      ['predicting', 'predicting'],
      ['done', 'done'],
    ];
    for (const [input, expected] of mappings) {
      const actual = client.normalizeProcessingStage(input);
      if (actual !== expected) {
        const msg = `FAIL: normalizeProcessingStage("${input}") returned "${actual}", expected "${expected}"`;
        console.log(`❌ ${msg}`);
        failures.push(msg);
      } else {
        console.log(`✅ PASS: "${input}" correctly maps to "${expected}"`);
      }
    }
  } else {
    const msg = `FAIL: normalizeProcessingStage helper is not exported from client.ts`;
    console.log(`❌ ${msg}`);
    failures.push(msg);
  }

  // Check 4: Test real mock modes (?fixture=sample, ?fixture=failed, ?mock=true)
  console.log('\n----------------------------------------------------------------');
  console.log('MOCK FIXTURE EXECUTION TESTS:');
  console.log('----------------------------------------------------------------');
  for (const query of ['?fixture=sample', '?fixture=failed', '?mock=true']) {
    globalThis.window = { location: { search: query } };
    const mockObserved = [];
    // Fast forward timeouts during mock test
    const origSetTimeout = globalThis.setTimeout;
    globalThis.setTimeout = (fn) => origSetTimeout(fn, 1);
    try {
      const res = await client.analyzeVideo({ name: 'mock.mov' }, (s) => mockObserved.push(s));
      const uniqueMock = mockObserved.filter((s, i) => i === 0 || s !== mockObserved[i - 1]);
      const expectedMockSeq = ['started', 'extraction', 'filtering', 'predicting', 'done'];
      if (JSON.stringify(uniqueMock) === JSON.stringify(expectedMockSeq)) {
        console.log(`✅ PASS: Query "${query}" executed all stages in order: ${JSON.stringify(uniqueMock)} (status=${res.status})`);
      } else {
        const msg = `FAIL: Query "${query}" stages: ${JSON.stringify(uniqueMock)}`;
        console.log(`❌ ${msg}`);
        failures.push(msg);
      }
    } finally {
      globalThis.setTimeout = origSetTimeout;
    }
  }

  console.log('\n================================================================');
  if (failures.length > 0) {
    console.log(`OVERALL RESULT: FAILED (${failures.length} failure(s))`);
    console.log('================================================================');
    process.exit(1);
  } else {
    console.log('OVERALL RESULT: PASSED (All stage mappings verified)');
    console.log('================================================================');
    process.exit(0);
  }
}

runTest().catch((err) => {
  console.error('Fatal error during test:', err);
  process.exit(1);
});
