/** #6778 / #6621: which model names a client sends are Strata's own catalog ids. The same rule as `strata serve` (terminal/serve/server.py check_model):
 *  a request that names one of these but not the loaded model gets a clear "not loaded" answer, while a placeholder another app sends ("gpt-4o", "claude-5-5-sonnet") is still
 *  served by the one loaded model (#5312). */
const PREFIXES = ['inkling-2-mini', 'hy4-flash', 'ling-3.2-air', 'nemochonk', 'muse-glimmer', 'glimmer-', 'deepseek-v4.1-flash', 'deepseek41', 'mistral-5-nano', 'comet-60b-a12b',
  'qwen4-35b-a3b', 'qwen3.8-flash-next', 'qwen3.6-', 'qwen3.5-', 'ornith-1.5-'];
const SIZE_NAME = /^(?:(?:ud-)?i?q\d_[0-9a-z_]+(?:-v\d+)?|sq-\d+|gyro-[a-z]|gsq-rco-[0-9.]+)$/;
const FAMILY_PREFIX = /^(?:qwen3\.8-flash-next|qwen3\.6-35b-a3b|ornith-1\.5-35b-a3b|hy4-flash|inkling-2-mini|ling-3\.2-air|nemochonk|muse-glimmer|deepseek-v4\.1-flash(?:-1214)?|deepseek41|qwen4-35b-a3b)-/;
const NEMOCHONK_LONG_NAME = /^nemochonk-nano-95b-a7b(?:-preview$)?(?=-|$)/;
// "muse-glimmer-1.5-30b-<build>", "muse-glimmer-<build>" and the catalog's "glimmer-<build>" are one model. A bare "glimmer" is not a catalog id.
const MUSE_NAME = /^(?:muse-|(?=glimmer-))glimmer(?:-1\.5-30b)?(?=-|$)/;

export const looksLikeStrataModelId = name => {
  if (typeof name !== 'string') return false;
  const asked = name.trim().toLowerCase();
  return !!asked && (PREFIXES.some(p => asked.startsWith(p)) || SIZE_NAME.test(asked));
};

/** True when `asked` is the loaded model's name with or without its family prefix ("qwen3.8-flash-next-iq3_s" and "iq3_s"). */
export const sameModelName = (asked, loaded) => {
  const canonical = s => String(s ?? '').trim().toLowerCase().replace(NEMOCHONK_LONG_NAME, 'nemochonk').replace(MUSE_NAME, 'muse-glimmer');
  const want = canonical(asked), have = canonical(loaded);
  if (!want || !have) return false;
  // Strip at most one side. Qwen4 Ultra and NemoChonk Ultra are different models.
  return want === have || want.replace(FAMILY_PREFIX, '') === have || want === have.replace(FAMILY_PREFIX, '')
    || (PREFIXES.includes(want) && have.startsWith(want + '-'));
};

export const notLoadedMessage = (asked, loadedIds) => {
  const shown = String(asked).slice(0, 80);
  const ids = (loadedIds ?? []).filter(Boolean);
  if (!ids.length) return `The model "${shown}" is not loaded.`;
  return `The model "${shown}" is not loaded; currently serving ${ids.map(i => `"${i}"`).join(', ')}. Load "${shown}" in Strata, or send one of the loaded names as "model".`;
};
