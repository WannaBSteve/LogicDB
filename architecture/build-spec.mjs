import { writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const translations = {
  en: {
    layers: ['Serving agent', 'Shared infrastructure', 'Database evolution'],
    flows: ['Request', 'Observation', 'Operation access', 'State access', 'Evolution'],
    groups: ['01  SERVING AGENT', 'SHARED INFRASTRUCTURE', '02  DATABASE EVOLUTION'],
    nodes: {
      request: ['Analytical question', 'Question over the database', 'Revenue by region?'],
      sketch: ['Analytical sketch', 'Waypoints + checks', 'Resolved in sequence'],
      solve: ['Waypoint solver', 'Inspect · link · execute', 'Validate + revisit'],
      answer: ['Checked answer', 'Solved waypoints', 'Request result'],
      workload: ['Workload context', 'Execution trace + evidence', 'Access footprint'],
      openops: ['OpenOps', 'Shared operation registry', 'Contracts + capabilities'],
      state: ['Database state', 'Schema + published objects', 'Visible to later requests'],
      advise: ['Advisors', 'Layout · index · reuse', 'Observed-work proposals'],
      select: ['Joint selection', 'Routes + budgets', 'Compatible target'],
      build: ['Private build', 'Outside published state', 'Measure build cost'],
      replay: ['Paired replay', 'Results + latency', 'Refine harmful actions'],
      publish: ['Publication', 'Version + result checks', 'Update DB state'],
    },
    labels: {
      q: 'question', s: 'waypoints', a: 'validated work', z: 'answer',
      trace: 'trace + support', ops: 'available operations', state: 'schema + objects',
      demand: 'observed demand', contracts: 'action contracts', baseline: 'current state',
      candidates: 'candidates', target: 'target', measured: 'build',
      refine: 'measure + refine', commit: 'publish',
    },
  },
  zh: {
    layers: ['分析 Agent', '共享基础层', '数据库演化'],
    flows: ['请求', '执行观测', '算子访问', '状态访问', '演化'],
    groups: ['01  分析 AGENT', '共享基础层', '02  数据库演化'],
    nodes: {
      request: ['分析问题', '面向数据库提问', '哪个区域营收最高？'],
      sketch: ['分析草图', '检查点 + 校验', '逐个求解'],
      solve: ['检查点求解', '探查 · 关联 · 执行', '校验与重访'],
      answer: ['核对后的答案', '组合已完成检查点', '本次请求的结果'],
      workload: ['负载上下文', '执行轨迹 + 有效证据', '数据访问足迹'],
      openops: ['OpenOps', '共享操作注册表', '契约 + 能力'],
      state: ['数据库状态', '模式 + 已发布对象', '供后续请求使用'],
      advise: ['候选生成', '布局 · 索引 · 复用', '基于已观察工作'],
      select: ['联合选择', '访问路径 + 预算', '兼容的目标配置'],
      build: ['私有构建', '已发布状态之外', '测量构建开销'],
      replay: ['成对重放', '比较结果与延迟', '修正有害动作'],
      publish: ['发布', '版本 + 结果检查', '更新数据库状态'],
    },
    labels: {
      q: '问题', s: '检查点', a: '有效执行', z: '答案',
      trace: '轨迹 + 证据', ops: '可用操作', state: '模式 + 对象',
      demand: '已观察需求', contracts: '操作契约', baseline: '当前状态',
      candidates: '候选', target: '目标', measured: '私有构建',
      refine: '测量与修正', commit: '发布',
    },
  },
};

const layout = [
  ['request', 'serve', 36, 145, 210, 128],
  ['sketch', 'serve', 302, 145, 210, 128],
  ['solve', 'serve', 568, 145, 222, 128],
  ['answer', 'serve', 1050, 145, 194, 128],
  ['workload', 'shared', 80, 392, 286, 112],
  ['openops', 'shared', 497, 392, 286, 112],
  ['state', 'shared', 914, 392, 286, 112],
  ['advise', 'evolve', 36, 670, 208, 130],
  ['select', 'evolve', 286, 670, 208, 130],
  ['build', 'evolve', 536, 670, 208, 130],
  ['replay', 'evolve', 786, 670, 208, 130],
  ['publish', 'evolve', 1036, 670, 208, 130],
];

function spec(lang) {
  const t = translations[lang];
  const edge = (from, to, flow, key, labelPos, extra = {}) =>
    ({ from, to, flow, label: t.labels[key], labelPos, ...extra });
  return {
    lang: lang === 'zh' ? 'zh-CN' : 'en',
    pageTitle: lang === 'zh' ? 'LogicDB 架构' : 'LogicDB architecture',
    width: 1280,
    theme: 'drafting',
    layers: [
      { id: 'serve', label: t.layers[0], color: 'blue' },
      { id: 'shared', label: t.layers[1], color: 'purple' },
      { id: 'evolve', label: t.layers[2], color: 'green' },
    ],
    flows: [
      { id: 'request', label: t.flows[0], color: 'blue' },
      { id: 'observation', label: t.flows[1], color: 'amber' },
      { id: 'operation', label: t.flows[2], color: 'purple' },
      { id: 'state', label: t.flows[3], color: 'cyan', dash: true },
      { id: 'evolution', label: t.flows[4], color: 'green' },
    ],
    groups: [
      { id: 'serving', label: t.groups[0], x: 16, y: 118, w: 1248, h: 180, color: 'blue' },
      { id: 'infra', label: t.groups[1], x: 16, y: 360, w: 1248, h: 170, color: 'purple', solid: true },
      { id: 'evolution', label: t.groups[2], x: 16, y: 640, w: 1248, h: 185, color: 'green' },
    ],
    nodes: layout.map(([id, layer, x, y, w, h]) => {
      const [title, sub, line] = t.nodes[id];
      return { id, short: title, layer, x, y, w, h, title, sub, lines: [line] };
    }),
    edges: [
      edge('request.r', 'sketch.l', 'request', 'q', [274, 130]),
      edge('sketch.r', 'solve.l', 'request', 's', [542, 130]),
      edge('solve.r', 'answer.l', 'request', 'a', [922, 130]),
      edge('solve.b@0.22', 'workload.t@0.80', 'observation', 'trace', [411, 307], { mid: 315 }),
      edge('openops.t@0.63', 'solve.b@0.35', 'operation', 'ops', [713, 316], { mid: 330 }),
      edge('state.t@0.16', 'solve.b@0.83', 'state', 'state', [855, 293], { mid: 297 }),
      edge('workload.b@0.21', 'advise.t@0.70', 'observation', 'demand', [136, 586], { mid: 585 }),
      edge('openops.b@0.22', 'advise.t@0.95', 'operation', 'contracts', [410, 608], { mid: 612 }),
      edge('state.b@0.20', 'build.t@0.92', 'state', 'baseline', [797, 555], { mid: 566 }),
      edge('advise.r', 'select.l', 'evolution', 'candidates', [304, 646]),
      edge('select.r', 'build.l', 'evolution', 'target', [514, 652]),
      edge('build.r', 'replay.l', 'evolution', 'measured', [771, 623]),
      edge('replay.r', 'publish.l', 'evolution', 'refine', [1014, 652]),
      edge('publish.t@0.78', 'state.b@0.82', 'evolution', 'commit', [1163, 589], { mid: 592 }),
    ],
    wireLegend: false,
  };
}

for (const lang of ['en', 'zh']) {
  writeFileSync(join(here, lang === 'en' ? 'logicdb.spec.json' : 'logicdb.zh.spec.json'),
    JSON.stringify(spec(lang), null, 2) + '\n');
}
