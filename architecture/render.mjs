import { execFileSync } from 'node:child_process';
import { readFileSync, writeFileSync } from 'node:fs';
import { homedir } from 'node:os';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { iconCss } from './icons.mjs';

const here = dirname(fileURLToPath(import.meta.url));
const renderer = process.env.ARCH_DIAGRAM_SKILL || join(homedir(), '.codex/skills/arch-diagram');
const license = readFileSync(join(here, 'licenses/arch-diagram-MIT.txt'), 'utf8');
const theme = readFileSync(join(here, 'theme.css'), 'utf8');

execFileSync(process.execPath, [join(here, 'build-spec.mjs')], { stdio: 'inherit' });
for (const suffix of ['', '.zh']) {
  const filename = `logicdb${suffix}`;
  const output = join(here, `${filename}.html`);
  execFileSync(process.execPath, [join(renderer, 'scripts/build.mjs'),
    join(here, `${filename}.spec.json`), output], { stdio: 'inherit' });
  const html = readFileSync(output, 'utf8').replace(
    '<head>', `<head>\n<!-- Diagram renderer: arch-diagram-skill (MIT)\n${license}\n-->`,
  ).replace('</head>', `<style>${theme}\n${iconCss()}</style>\n</head>`);
  writeFileSync(output, html);
}
