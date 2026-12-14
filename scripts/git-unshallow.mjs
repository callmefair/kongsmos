// 빌드 전 준비: 클라우드 빌드(Cloudflare 등)는 보통 최신 커밋만 받는 "얕은 clone"을 해서
// Hugo가 git으로 계산하는 수정일(lastmod)이 전부 마지막 커밋 날짜로 같아짐.
// 얕은 clone이면 전체 기록을 받아오고, 아니면(로컬) 아무것도 안 함.
// 어떤 경우에도 빌드를 실패시키지 않음 (실패하면 수정일만 부정확해짐).
import { execSync } from "node:child_process";

const run = (cmd) => execSync(cmd, { stdio: ["ignore", "pipe", "pipe"] }).toString().trim();

try {
  if (run("git rev-parse --is-shallow-repository") === "true") {
    console.log("[git-unshallow] 얕은 clone 감지 → 전체 기록 받는 중");
    run("git fetch --unshallow --quiet");
    console.log("[git-unshallow] 완료");
  }
} catch (e) {
  console.warn("[git-unshallow] 건너뜀 (수정일이 부정확할 수 있음):", e.message.split("\n")[0]);
}
