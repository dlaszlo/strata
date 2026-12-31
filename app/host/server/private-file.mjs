/** Owner-only files. POSIX: mode 0600. Windows: a protected ACL naming only the current user (NTFS has no mode bits). */
import { chmodSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { basename, dirname, join, resolve } from 'node:path';
import { tmpdir } from 'node:os';

// Name the Windows tools by path: Git for Windows puts a different whoami first on PATH.
const system32 = name => join(process.env.SystemRoot || 'C:\\Windows', 'System32', name);

let userSid = null;
/** The current user's SID, read once with whoami (language independent). */
export function currentUserSid(exec = execFileSync) {
  if (exec === execFileSync && userSid) return userSid;
  const out = exec(system32('whoami.exe'), ['/user', '/fo', 'csv', '/nh'], { encoding: 'utf8', timeout: 10000, windowsHide: true });
  const match = /S-1-\d+(?:-\d+)+/.exec(out);
  if (!match) throw new Error('Could not read the current Windows user.');
  if (exec === execFileSync) userSid = match[0];
  return match[0];
}

let warnedAclBlock = false;
function warnWindowsAclSkipped(tool, err) {
  if (warnedAclBlock) return;
  warnedAclBlock = true;
  const detail = err?.code ?? err?.status ?? err?.message ?? 'blocked';
  console.warn(`[strata] Warning: could not tighten Windows permissions via ${tool} (${detail}); continuing with default user-profile ACL.`);
}

export function makePrivate(path, { platform = process.platform, exec = execFileSync } = {}) {
  if (platform !== 'win32') { chmodSync(path, 0o600); return; }
  // /grant:r replaces entries for just one SID. Even after disabling inheritance, other explicit grants
  // would survive. Restore a complete protected DACL in one operation using icacls' UTF-16LE format.
  const file = resolve(path), name = basename(file), sid = currentUserSid(exec);
  if (!name || /[\r\n]/.test(name)) throw new Error('Invalid private file name.');
  const scratch = mkdtempSync(join(tmpdir(), 'strata-acl-'));
  try {
    const acl = join(scratch, 'file.acl');
    writeFileSync(acl, `\uFEFF${name}\r\nD:P(A;;FA;;;${sid})\r\n`, { encoding: 'utf16le', flag: 'wx' });
    exec(system32('icacls.exe'), [dirname(file), '/restore', acl],
      { stdio: 'ignore', timeout: 15000, windowsHide: true });
  } finally { rmSync(scratch, { recursive: true, force: true }); }
  // The owner too, so a file an elevated run made is not left owned by Administrators (needs the right to; best effort).
  try { exec(system32('icacls.exe'), [path, '/setowner', `*${sid}`], { stdio: 'ignore', timeout: 15000, windowsHide: true }); } catch { /* the explicit entry above already opens it to the user */ }
}

/**
 * Owner-only folder. POSIX: mode 0700. Windows: a protected ACL naming only the current user that the files made inside inherit,
 * so a file written later (a chat saved every second) is private without a tool run per write.
 */
export function makePrivateDir(path, { platform = process.platform, exec = execFileSync } = {}) {
  if (platform !== 'win32') { chmodSync(path, 0o700); return; }
  // #12518: graceful fallback when Windows HIPS blocks icacls.exe so opening the chat library never fails.
  let sid;
  try { sid = currentUserSid(exec); }
  catch (err) { warnWindowsAclSkipped('whoami.exe', err); return; }
  try {
    exec(system32('icacls.exe'), [path, '/grant:r', `*${sid}:(OI)(CI)F`, '/inheritance:r'],
      { stdio: 'ignore', timeout: 15000, windowsHide: true });
  } catch (err) {
    warnWindowsAclSkipped('icacls.exe', err);
  }
}
