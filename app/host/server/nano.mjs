/**
 * Mistral 5 Nano (NemoChonk-Nano-95B-A7B) runs on its own engine program strata-nano; the run config says so with arch `nano`
 * (terminal/serve/nano_kind.py is the Python side: the engine's arguments, the conversation key, the reply's dialect).
 */
export const NANO_ARCH = 'nano';
export const isNano = config => config?.arch === NANO_ARCH;
