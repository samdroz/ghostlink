/**
 * The relayer / paymaster.
 *
 * In plain language: users never pay fees or even hold SOL to use
 * GhostLink; this service wraps their signed messages and proofs in
 * transactions and pays. It can't forge anything — the programs demand
 * the user's own signature or proof inside every instruction — so the
 * worst a hacked relayer can do is stop working. Spam control: per-IP
 * and per-wallet rate limits, simulation before any reservation, a
 * rolling daily spend budget, and an optional allowlist of origins whose
 * pockets it will create. What the programs cannot stop is a registered
 * identity asking for many successful but useless transactions (one
 * pocket per invented origin, each costing rent): the budget and the
 * origin allowlist bound that, and a part of the budget that only
 * revoke, cancel and sweep may use keeps those available meanwhile.
 *
 * Every error response is `{ error, code }`: `error` is a message for
 * people, `code` a stable machine-readable reason clients branch on
 * (`relayerErrorCode` below; the SDK's `RelayerErrorCode` lists them).
 *
 * The instruction allowlist is this file: register, snapshot,
 * open_session_v2, sweep_home (plus the home's missing token accounts),
 * propose/cancel change, revoke_session. Nothing else is ever built or
 * signed.
 */
import { createPublicKey, verify } from "node:crypto";
import type { Server } from "node:http";
import {
  Connection,
  Keypair,
  PublicKey,
  Transaction,
  TransactionInstruction,
} from "@solana/web3.js";
import bs58 from "bs58";
import {
  bytesToHex,
  hexToBytes,
  ownerSweepDigest,
  type OpenSessionRequest,
  type OwnerActionRequest,
  type RegisterRequest,
  type RelayerReceipt,
  type SnapshotRequest,
} from "@ghostlink/common";
import {
  HttpError,
  type Handler,
  RateLimiter,
  Router,
  POCKET_ACCOUNT_SIZE,
  badRequest,
  bindingPda,
  cancelChangeIx,
  censusConfigPda,
  clientIp,
  computeBudget,
  decodeBase58,
  ed25519Ix,
  isPocketAccount,
  openSessionIx,
  pocketPda,
  proposeChangeIx,
  readCensusFee,
  registerIx,
  revokeSessionIx,
  snapshotIx,
  sweepHomeIx,
} from "@ghostlink/service-kit";
import { policyFromDtoBytes } from "./policy.js";
import { MAX_TOKEN_PAIRS, MAX_TRANSACTION_BYTES, prepareRecoverySweep, receiptPair, signedSize } from "./recovery.js";
import { RelayerJournal, type RelayerPacket, type RelayerWork } from "./journal.js";
import { RelayerSubmission, requestIdentity } from "./submission.js";
import { RelayerOperations, type OperationsOptions } from "./operations.js";

export interface RelayerDeps {
  journal: RelayerJournal;
  connection: Connection;
  payer: Keypair;
  /** Lamports a wallet must hold before we pay for its registration. */
  minWalletLamports?: bigint;
  /** Lowercase hex domain hashes whose pockets this relayer creates; unset = any. */
  allowedDomainHashes?: Set<string>;
  /** Honour X-Forwarded-For (only behind a proxy you control). */
  trustProxy?: boolean;
  /** Transactions in flight at once; default 8. */
  maxInFlight?: number;
  /** Operational SOL floor, independent of daily spending permission. */
  minimumBalanceLamports?: number;
  /** Highest census snapshot fee this relayer pays, in lamports; default 1,000,000 (0.001 SOL). */
  maxSnapshotFeeLamports?: bigint;
  /** Probe timing overrides for controlled deployments and deterministic tests. */
  probe?: Pick<OperationsOptions, "probeIntervalMs" | "probeTimeoutMs" | "freshnessMs" | "progressTimeoutMs" | "clock">;
}

/** Owner actions that end or leave a pocket are owner work. Proposing a new home is ordinary work. */
function workOf(path: string, action: unknown): RelayerWork {
  if (path === "/snapshot") return "snapshot";
  if (path !== "/owner-action") return "general";
  return action === "sweep" ? "sweep" : action === "revoke" || action === "cancel" ? "owner" : "general";
}

/**
 * Stable codes for the fixed messages this relayer answers with, including
 * those thrown by its journal, submission and readiness modules. Other
 * errors take their status's code. Messages may be reworded; codes may not.
 */
const ERROR_CODES: Readonly<Record<string, string>> = {
  "rate limited": "rate_limited",
  "that holding was snapshotted less than a minute ago": "snapshot_cooldown",
  "this relayer only creates pockets for its partner apps": "partner_only",
  "request ID is bound to different content": "request_conflict",
  "an equivalent request is still in progress; retry it under its original request ID, or this one later": "duplicate_request",
  "this sweep was already carried out; make a new owner proof to sweep again": "already_served",
  "submission not found": "not_found",
  "transaction failed simulation; nothing was reserved or broadcast": "simulation_failed",
  "relayer is draining": "draining",
  "relayer not ready or busy; retain the original request": "not_ready",
  "relayer not ready; retain the original request": "not_ready",
  "relayer busy; retain the original request": "not_ready",
  "relayer daily budget exhausted": "budget_exhausted",
  "relayer daily sweep rent budget exhausted": "budget_exhausted",
  "relayer daily snapshot limit reached": "budget_exhausted",
  "daily limit for this action on this pocket reached; try again later": "rate_limited",
  "daily rent for new home token accounts of this pocket used up; sweep into existing ones or try again later": "rate_limited",
  "relayer funding reserve unavailable": "reserve_unavailable",
  "relayer journal capacity exhausted": "journal_full",
  "transaction simulation unavailable; nothing was reserved; retry the same request": "simulation_unavailable",
  "account rent unavailable; try again later": "chain_unavailable",
  "transaction context unavailable": "chain_unavailable",
  "transaction fee unavailable or excessive": "chain_unavailable",
  "census fee configuration unavailable; try again later": "census_fee_unavailable",
  "census snapshot fee exceeds this relayer's limit": "snapshot_fee_too_high",
};
const STATUS_CODES: Readonly<Record<number, string>> = {
  400: "bad_request", 403: "partner_only", 404: "not_found", 409: "request_conflict", 413: "body_too_large",
  422: "simulation_failed", 429: "rate_limited", 500: "internal", 503: "unavailable",
};

/** The stable code of an HTTP error this relayer answers with. */
export function relayerErrorCode(status: number, message: string): string {
  return ERROR_CODES[message] ?? STATUS_CODES[status] ?? "unknown";
}

/** Answers an expected refusal as `{ error, code }`; anything else stays an opaque 500 from the router. */
function coded(handler: Handler): Handler {
  return async (request) => {
    try { return await handler(request); }
    catch (error) {
      if (!(error instanceof HttpError)) throw error;
      return { status: error.status, json: { error: error.message, code: relayerErrorCode(error.status, error.message) } };
    }
  };
}

export function buildServer(deps: RelayerDeps): Server & { drain(): void; readonly active: number; operations: RelayerOperations } {
  deps.journal.assertSubmissionAllowed();
  const { connection, payer } = deps;
  if (!deps.journal || deps.journal.scope.payer !== payer.publicKey.toBase58()) throw new Error("relayer requires a journal bound to its payer");
  const minimumBalanceLamports = deps.minimumBalanceLamports ?? 50_000_000;
  if (!Number.isSafeInteger(minimumBalanceLamports) || minimumBalanceLamports < 20_000) throw new Error("relayer reserve must cover its maximum network fee");
  let operations: RelayerOperations;
  const submissions = new RelayerSubmission(connection, deps.journal, BigInt(minimumBalanceLamports), work => operations.assertPreparationReady(work));
  operations = new RelayerOperations({ connection, payer: payer.publicKey, genesisHash: deps.journal.scope.genesisHash, journal: deps.journal,
    minimumBalanceLamports, maxInFlight: deps.maxInFlight, ...deps.probe,
    reconcile: async ids => { await Promise.allSettled(ids.map(id => submissions.status(id))); } });
  let draining = false;
  const minLamports = deps.minWalletLamports ?? 10_000_000n; // 0.01 SOL
  const ipLimiter = new RateLimiter(30, 60_000);
  const walletLimiter = new RateLimiter(3, 60_000);
  const snapshotLimiter = new RateLimiter(1, 60_000);
  const maxSnapshotFee = deps.maxSnapshotFeeLamports ?? 1_000_000n;
  if (typeof maxSnapshotFee !== "bigint" || maxSnapshotFee < 0n) throw new Error("invalid census snapshot fee limit");
  const router = new Router({ trustProxy: deps.trustProxy });

  function throttle(raw: Parameters<typeof clientIp>[0]): void {
    if (!ipLimiter.allow(clientIp(raw, deps.trustProxy))) throw new HttpError(429, "rate limited");
  }

  async function rentFor(size: number): Promise<bigint> {
    const rent = await connection.getMinimumBalanceForRentExemption(size, "confirmed");
    if (!Number.isSafeInteger(rent) || rent <= 0) throw new HttpError(503, "account rent unavailable; try again later");
    return BigInt(rent);
  }

  /** `rent` is every lamport a program takes beyond the network fee: account rent or the census fee. */
  interface Preparation { instructions: TransactionInstruction[]; rent: bigint; signers?: Keypair[];
    tokenPairs?: RelayerReceipt["tokenPairs"];
    /** The account this creates, when only one request at a time may be paid to create it. */
    creates?: PublicKey;
    /** The pocket and action, of which only one request at a time may be paid for, however it is written or proved. */
    exclusive?: string;
    sweep?: RelayerPacket["sweep"];
    /**
     * Charges the wallet's or holding's own quota. It runs only once the transaction has simulated
     * cleanly, so nobody can use up another person's quota with requests that would never land.
     */
    admit?: () => void }
  function paid(path: string, prepare: (request: Parameters<Handler>[0]) => Promise<Preparation>): void {
    router.post(path, coded(async request => {
      throttle(request.raw);
      if (draining) throw new HttpError(503, "relayer is draining");
      let release: (() => void) | undefined;
      try {
        const body = objectBody(request.body);
        let identity: ReturnType<typeof requestIdentity>;
        try { identity = requestIdentity(path, body); } catch { throw badRequest("valid requestIdHex required; snapshot retries must reuse their original ID"); }
        const prior = deps.journal.get(identity.id);
        if (prior && prior.digest !== identity.digest) throw new HttpError(409, "request ID is bound to different content");
        const work = workOf(path, body.action);
        release = operations.acquire(prior?.packet ? "reconcile" : "new", work);
        if (!release) {
          const { ownerActionsOnly } = operations.snapshot();
          throw new HttpError(503, (ownerActionsOnly && operations.generalLimit) || "relayer not ready or busy; retain the original request");
        }
        let admit: (() => void) | undefined;
        const receipt = await submissions.submit(identity.id, identity.digest, async () => {
            const plan = await prepare(request);
            admit = plan.admit;
            // One request at a time is paid for per pocket and owner action, or per account created,
            // or else per exact content. A snapshot is a new observation under each ID, bounded by
            // its own quota and daily total.
            const exclusive = path === "/snapshot" ? undefined : plan.exclusive ?? plan.creates?.toBase58() ?? identity.digest;
            // Build on a context that includes the last one that landed, or this one would be refused as a duplicate of it.
            const minContextSlot = Math.max(operations.minimumSlot, exclusive === undefined ? 0 : deps.journal.landedSlot(exclusive));
            const latest = await connection.getLatestBlockhashAndContext({ commitment: "confirmed", minContextSlot });
            if (!Number.isSafeInteger(latest.context.slot) || latest.context.slot < minContextSlot) throw new HttpError(503, "transaction context unavailable");
            const tx = new Transaction({ feePayer: payer.publicKey, ...latest.value }).add(...plan.instructions);
            tx.sign(payer, ...(plan.signers ?? []));
            const bytes = tx.serialize(), fee = await connection.getFeeForMessage(tx.compileMessage(), "confirmed");
            if (!Number.isSafeInteger(fee.context.slot) || fee.context.slot < latest.context.slot ||
              !Number.isSafeInteger(fee.value) || fee.value === null || fee.value < 0 || fee.value > 20_000) throw new HttpError(503, "transaction fee unavailable or excessive");
            return { rawBase64: bytes.toString("base64"), signature: bs58.encode(tx.signature!), blockhash: latest.value.blockhash,
              lastValidBlockHeight: latest.value.lastValidBlockHeight, minContextSlot: latest.context.slot,
              feeLamports: fee.value.toString(), rentLamports: plan.rent.toString(), tokenPairs: plan.tokenPairs, sweep: plan.sweep,
              ...(exclusive === undefined ? {} : { exclusive }) };
        }, work, () => admit?.());
        return { status: receipt.state === "failed" ? 502 : ["confirmed", "finalized"].includes(receipt.state) ? 200 : 202, json: receipt };
      } finally { release?.(); }
    }));
  }
  router.get("/submissions/:requestIdHex", coded(async ({ params, raw }) => {
    throttle(raw);
    if (draining) throw new HttpError(503, "relayer is draining");
    const id = params.requestIdHex!;
    if (!submissions || !/^[0-9a-f]{64}$/.test(id) || !deps.journal.get(id)) throw new HttpError(404, "submission not found");
    const release = operations.acquire("reconcile");
    if (!release) throw new HttpError(503, "relayer busy; retain the original request");
    try { return { json: await submissions.status(id) }; }
    finally { release(); }
  }));
  // A journal retired after a failed rollback cannot come back in this process; a restart reopens it.
  router.get("/health", async () => ({
    status: deps.journal.open ? 200 : 503,
    json: {
      ok: deps.journal.open,
      payer: payer.publicKey.toBase58(),
      spentLamports24h: operations.snapshot().spentLamports24h,
      dailyBudgetLamports: deps.journal.dailyBudget.toString(),
      ownerReserveLamports: deps.journal.limits.ownerReserve.toString(),
      sweepRentBudgetLamports: deps.journal.limits.sweepRentBudget.toString(),
      pocketSweepRentLamports: deps.journal.limits.pocketSweepRent.toString(),
      pocketActionsPerDay: deps.journal.limits.dailyRepeats,
      snapshotsPerDay: deps.journal.limits.dailySnapshots,
      restrictedToPartners: Boolean(deps.allowedDomainHashes),
    },
  }));
  router.get("/ready", async () => {
    const { ready, ownerActionsOnly, checks } = operations.snapshot();
    return { status: ready ? 200 : 503, json: { ready, ownerActionsOnly, checks }, headers: { "cache-control": "no-store", "retry-after": "1" } };
  });

  paid("/register", async ({ body, raw }) => {
    const req = objectBody(body) as Partial<RegisterRequest>;
    const wallet = pubkey(req.walletPubkey, "walletPubkey");
    const signature = hex(req.signatureHex, 64, "signatureHex");
    const message = hex(req.messageHex, undefined, "messageHex");
    const commitment = hex(req.commitmentHex, 32, "commitmentHex");
    if (!signedBy(wallet, message, signature)) throw badRequest("signatureHex must be the wallet's signature of messageHex");
    const balance = await connection.getBalance(wallet);
    if (BigInt(balance) < minLamports) throw badRequest("wallet below the minimum balance");
    const pre = ed25519Ix(wallet.toBytes(), signature, message);
    const reg = registerIx(payer.publicKey, wallet, commitment);
    // Registry Binding: discriminator + leaf index + commitment + slot.
    return { instructions: [pre, reg], rent: await rentFor(8 + 8 + 32 + 8), creates: bindingPda(wallet),
      admit: () => { if (!walletLimiter.allow(wallet.toBase58())) throw new HttpError(429, "rate limited"); } };
  });

  paid("/snapshot", async ({ body, raw }) => {
    const req = objectBody(body) as Partial<SnapshotRequest>;
    const wallet = pubkey(req.wallet, "wallet");
    const holding = pubkey(req.holding, "holding");
    // The census charges its configured fee into its vault. Pay at most the
    // fee read here, so a fee raised before landing fails instead of costing more.
    let fee: bigint;
    try { fee = readCensusFee(await connection.getAccountInfo(censusConfigPda(), "confirmed")); }
    catch { throw new HttpError(503, "census fee configuration unavailable; try again later"); }
    if (fee > maxSnapshotFee) throw new HttpError(503, "census snapshot fee exceeds this relayer's limit");
    // A snapshot transaction may hold only compute-budget and snapshot instructions.
    const ix = snapshotIx(payer.publicKey, wallet, holding, fee);
    // One snapshot per (wallet, holding) per minute: each one costs the
    // census fee as well as the network fee.
    return { instructions: [ix], rent: fee, admit: () => {
      if (!snapshotLimiter.allow(`${wallet.toBase58()}:${holding.toBase58()}`)) throw new HttpError(429, "that holding was snapshotted less than a minute ago");
    } };
  });

  paid("/open-session", async ({ body, raw }) => {
    const req = objectBody(body) as Partial<OpenSessionRequest>;
    const appId = hex(req.appIdHex, 32, "appIdHex");
    const domainHash = hex(req.domainHashHex, 32, "domainHashHex");
    if (req.sessionKind !== 0 && req.sessionKind !== 1) throw badRequest("sessionKind must be 0 or 1");
    const pocket = pocketPda(appId);
    const exists = isPocketAccount(await connection.getAccountInfo(pocket, "confirmed"), appId);
    if (!exists && deps.allowedDomainHashes && !deps.allowedDomainHashes.has(Buffer.from(domainHash).toString("hex"))) {
      throw new HttpError(403, "this relayer only creates pockets for its partner apps");
    }
    if (!exists && !req.policy) throw badRequest("policy required to create a pocket");
    if (typeof req.claimHoldings !== "boolean") throw badRequest("claimHoldings must be a boolean");
    const ix = openSessionIx(payer.publicKey, {
      proofA: hex(req.proofAHex, 64, "proofAHex"),
      proofB: hex(req.proofBHex, 128, "proofBHex"),
      proofC: hex(req.proofCHex, 64, "proofCHex"),
      registryRoot: hex(req.registryRootHex, 32, "registryRootHex"),
      censusRoot: hex(req.censusRootHex, 32, "censusRootHex"),
      domainHash,
      appId,
      mint: pubkey(req.mint, "mint"),
      threshold: u64(req.threshold, "threshold"),
      minSlot: u64(req.minSlot, "minSlot"),
      claimHoldings: req.claimHoldings,
      sessionKind: req.sessionKind,
      sessionKey: hex(req.sessionKeyHex, 33, "sessionKeyHex"),
      sessionExpirySlot: u64(req.sessionExpirySlot, "sessionExpirySlot"),
      home: pubkey(req.home, "home"),
      policy: req.policy ? policyFromDtoBytes(req.policy) : undefined,
    });
    return { instructions: [computeBudget(400_000), ix], rent: exists ? 0n : await rentFor(POCKET_ACCOUNT_SIZE), creates: exists ? undefined : pocket };
  });

  paid("/owner-action", async ({ body, raw }) => {
    const req = objectBody(body) as Partial<OwnerActionRequest>;
    const pocket = pubkey(req.pocket, "pocket");
    const proof = {
      proofA: hex(req.proofAHex, 64, "proofAHex"),
      proofB: hex(req.proofBHex, 128, "proofBHex"),
      proofC: hex(req.proofCHex, 64, "proofCHex"),
      registryRoot: hex(req.registryRootHex, 32, "registryRootHex"),
      validUntil: unixTime(req.validUntil, "validUntil"),
    };
    const instructions: TransactionInstruction[] = [computeBudget(400_000)];
    let cost = 0n;
    let extraSigners: Keypair[] = [];
    let tokenPairs: RelayerReceipt["tokenPairs"];
    let sweep: RelayerPacket["sweep"];
    switch (req.action) {
      case "sweep": {
        const home = pubkey(req.home, "home");
        const pairs = req.tokenPairs ?? [];
        if (!Array.isArray(pairs) || pairs.length > MAX_TOKEN_PAIRS) {
          throw badRequest(`at most ${MAX_TOKEN_PAIRS} token pairs per sweep`);
        }
        const parsed = pairs.map((pair) => {
          const p = objectBody(pair);
          return {
            source: pubkey(p.source, "tokenPairs.source"),
            destination: p.destination === undefined ? undefined : pubkey(p.destination, "tokenPairs.destination"),
            mint: p.mint === undefined ? undefined : pubkey(p.mint, "tokenPairs.mint"),
          };
        });
        const prepared = await prepareRecoverySweep(connection,payer.publicKey,pocket,home,parsed);
        cost=prepared.rent;extraSigners=prepared.signers;
        tokenPairs=prepared.pairs.map(receiptPair);
        // The program accepts a sweep proof again until it expires. The digest names what a proof allows;
        // its bytes do not, because the same permission can be proven with other bytes.
        sweep = { authorization: bytesToHex(ownerSweepDigest(pocket.toBytes(), home.toBytes(), proof.validUntil)),
          sources: prepared.pairs.flatMap(p => p.destination ? [`${p.source.toBase58()}${p.skipped ? ":" + p.skipped : ""}`] : []) };
        const sweepOf = (count: number) => [
          ...prepared.instructions.slice(0, prepared.ends[count - 1] ?? 0),
          sweepHomeIx({ payer: payer.publicKey, pocket, home, auth: proof, tokenPairs: prepared.pairs.slice(0, count).flatMap(p => p.destination ? [p] : []) }),
        ];
        const fits = (count: number) => signedSize(payer.publicKey, [...instructions, ...sweepOf(count)]) <= MAX_TRANSACTION_BYTES;
        if (!fits(parsed.length)) {
          let most = parsed.length - 1;
          while (most > 0 && !fits(most)) most--;
          throw badRequest(`only the first ${most} of ${parsed.length} token pairs fit in one transaction; sweep the others separately`);
        }
        instructions.push(...sweepOf(parsed.length));
        break;
      }
      case "revoke":
        instructions.push(revokeSessionIx({ payer: payer.publicKey, pocket, auth: proof }));
        break;
      case "propose": {
        const change = hex(req.changeHex, undefined, "changeHex");
        if (change[0] === 0 && change.length === 33) {
          instructions.push(
            proposeChangeIx({
              payer: payer.publicKey,
              pocket,
              change: { home: new PublicKey(change.subarray(1)) },
              proof,
            }),
          );
        } else {
          throw badRequest("this relayer only submits home changes; policy changes are not supported here");
        }
        break;
      }
      case "cancel":
        instructions.push(cancelChangeIx({ payer: payer.publicKey, pocket, proof }));
        break;
      default:
        throw badRequest("unknown action");
    }
    return { instructions, rent: cost, signers: extraSigners, tokenPairs, sweep, exclusive: `${req.action}:${pocket.toBase58()}` };
  });

  // Convenience: derive a pocket address for an app id (read-only).
  router.get("/pocket/:appIdHex", coded(async ({ params }) => {
    const appId = hex(params.appIdHex, 32, "appIdHex");
    return { json: { pocket: pocketPda(appId).toBase58() } };
  }));

  const server = Object.assign(router.server(), { operations, drain: () => { draining = true; operations.drain(); } });
  server.once("listening", () => operations.start());
  server.once("close", () => operations.drain());
  return Object.defineProperty(server, "active", { get: () => operations.snapshot().active }) as ReturnType<typeof buildServer>;
}

function objectBody(value: unknown): Record<string, unknown> {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw badRequest("expected a JSON object");
  return value as Record<string, unknown>;
}

function hex(value: unknown, length: number | undefined, field: string): Uint8Array {
  if (typeof value !== "string") throw badRequest(`${field} required`);
  let bytes: Uint8Array;
  try {
    bytes = hexToBytes(value);
  } catch {
    throw badRequest(`${field} must be hex`);
  }
  if (length !== undefined && bytes.length !== length) throw badRequest(`${field} must be ${length} bytes`);
  return bytes;
}

function signedBy(wallet: PublicKey, message: Uint8Array, signature: Uint8Array): boolean {
  try {
    const key = createPublicKey({ format: "der", type: "spki", key: Buffer.concat([Buffer.from("302a300506032b6570032100", "hex"), wallet.toBytes()]) });
    return verify(null, message, key, signature);
  } catch { return false; }
}

function pubkey(value: unknown, field: string): PublicKey {
  if (typeof value !== "string") throw badRequest(`${field} required`);
  try {
    return new PublicKey(decodeBase58(value, 32));
  } catch {
    throw badRequest(`${field} must be a base58 public key`);
  }
}

function u64(value: unknown, field: string): bigint {
  if (typeof value !== "string" || !/^(0|[1-9][0-9]{0,19})$/.test(value)) throw badRequest(`${field} must be a u64 decimal string`);
  const v = BigInt(value);
  if (v > 0xffffffffffffffffn) throw badRequest(`${field} exceeds u64`);
  return v;
}

/** Unix seconds that fit the program's i64. */
function unixTime(value: unknown, field: string): bigint {
  const v = u64(value, field);
  if (v >= 1n << 63n) throw badRequest(`${field} must be unix seconds`);
  return v;
}

export { bs58 };
