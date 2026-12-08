import type { DarklyHandle } from '../../wasm/pkg/darkly_wasm';
import { makeApi, type EngineApi, type EngineState, type RequestKind, type Transport } from './protocol_gen';

export type { RequestKind, EngineApi };

/** The `{ kind, message }` envelope the engine rejects a request with. */
interface EngineErrorEnvelope {
    kind: 'unknown_request' | 'bad_payload' | 'engine_error';
    message: string;
}

/** A request the engine refused: it couldn't be routed or decoded, or its
 *  handler surfaced a domain error. A real `Error`, so it carries a stack and
 *  reads like any other failure; `message` is the engine's, verbatim. */
export class EngineError extends Error {
    readonly kind: EngineErrorEnvelope['kind'];
    /** The request that failed, e.g. `poll_save_result`. */
    readonly request: RequestKind;

    constructor(request: RequestKind, envelope: EngineErrorEnvelope) {
        super(envelope.message);
        this.name = 'EngineError';
        this.kind = envelope.kind;
        this.request = request;
    }
}

/** Default sink for `post()` rejections: a fire-and-forget request that fails
 *  surfaces here instead of being swallowed by a bare `void`. */
export function reportEngineError(e: unknown): void {
    const err = e as Partial<EngineError> | undefined;
    // A request that found the engine already freed is lifecycle, not a
    // failure: the mount it belonged to is gone (teardown, HMR, a doc
    // swap). Keep it off the error log — users read that as breakage.
    if (err?.message === 'engine closed') {
        console.debug('[engine] request after close:', err?.kind ?? 'error');
        return;
    }
    console.error('[engine] request failed:', err?.kind ?? 'error', err?.message ?? e);
    // A raw exception (wasm trap, abort) carries the trapping frames only in
    // `stack` — without it a wedged engine reports a bare `unreachable`.
    if (!err?.kind && e instanceof Error && e.stack) console.error(e.stack);
}

/** The request surface of the engine: `send` (awaited) and `post`
 *  (fire-and-forget). Both {@link Engine} and the tool-session wrapper
 *  `SessionEngine` (`tools/tool_session.ts`) satisfy this shape. Helpers that
 *  only issue requests should accept this rather than the concrete `Engine`, so
 *  a session-scoped caller can hand in its cancellation-aware wrapper without a
 *  type mismatch. */
/** The minimal typed-request contract a tool/consumer needs: the generated
 *  per-kind {@link EngineApi}. Both the real {@link Engine} and a
 *  cancellation-scoped `SessionEngine` satisfy it, so consumers stay ignorant
 *  of which one drives them. */
export interface EngineRequests {
    readonly api: EngineApi;
}

interface Pending {
    /** The request kind, named in the {@link EngineError} if it fails. */
    kind: RequestKind;
    resolve: (value: any) => void;
    reject: (reason: EngineError) => void;
}

/** One dispatched request's result, marshalled from the wasm `drain`/`render`. */
interface RawResult {
    id: number;
    value?: unknown;
    bytes?: Uint8Array;
    error?: EngineErrorEnvelope;
}

interface DrainResult {
    busy: boolean;
    results?: RawResult[];
}

/** Cached, synchronously-readable snapshot of engine state the frontend mirrors,
 *  returned by {@link Engine.render} each frame. One struct for every value the
 *  UI caches (frame/thumbnail counters, document bools, the canvas window rect):
 *  they ride together because they all exist for the same reason (mirroring),
 *  not as a handful of loose return scalars. The UI reads this (sync) instead of
 *  awaiting per-value engine queries; grow it as the UI needs more.
 *
 *  Generated from the Rust `EngineState`, so a field added there reaches the
 *  frontend as a type error rather than a silent gap. */
export type { EngineState };

interface FrameStatus {
    busy: boolean;
    needsMore: boolean;
    /** Engine-state mirror (absent on a `busy` re-entrant render). */
    state?: EngineState;
    results?: RawResult[];
}

/** The async request/response boundary to the Darkly engine: the in-process
 *  transport. Wraps a wasm {@link DarklyHandle}: callers `send`/`post` requests
 *  by kind and the engine resolves them on a scheduled drain or at frame time.
 *
 *  Two drain trigger points share one FIFO: a `MessageChannel` macrotask
 *  (armed on first enqueue, drains promptly between frames) and {@link render}
 *  (drains under its borrow before compositing, for frame coherence). The
 *  scheduler yields to render, so a busy drain reschedules instead of blocking.
 *
 *  Worker/Tauri backends (P2/P3) reuse this same id→promise table over a
 *  different wire; only the `enqueue`/`drain` hop changes. */
export class Engine {
    private readonly handle: DarklyHandle;
    private readonly pending = new Map<number, Pending>();
    private nextId = 1;
    private drainScheduled = false;
    private readonly channel: MessageChannel;
    /// `free()` flips this: later requests reject instead of calling into a
    /// zeroed wasm pointer ("null pointer passed to rust"), and in-flight
    /// requests settle instead of awaiting a dead transport forever. The
    /// stale-caller case is an HMR remount — old-mount continuations still
    /// hold this Engine while the cleanup already freed the handle.
    private closed = false;

    /** The typed, per-kind request surface, the only public request API.
     *  Generated from the engine's method signatures (`protocol_gen.ts`);
     *  closes over this transport's private request/postFF hop. */
    readonly api: EngineApi;

    /** The private request/postFF hop, surfaced so a session wrapper can layer
     *  cancellation over the same transport (see `SessionEngine`). */
    readonly transport: Transport;

    constructor(handle: DarklyHandle) {
        this.handle = handle;
        this.channel = new MessageChannel();
        this.channel.port1.onmessage = () => this.runScheduledDrain();
        this.transport = {
            request: (kind, payload, bytes) => this.#request(kind, payload ?? {}, bytes),
            postFF: (kind, payload, bytes) => this.#postFF(kind, payload ?? {}, bytes),
        };
        this.api = makeApi(this.transport);
    }

    /** Awaited path: resolves with the response value (a binary response
     *  resolves with the JSON value plus a `bytes: Uint8Array` field). Rejects
     *  with an {@link EngineError} on protocol/handler failure. Private: the
     *  only public request surface is the typed {@link api}. */
    #request<T = any>(kind: RequestKind, payload: object = {}, bytes?: Uint8Array): Promise<T> {
        const id = this.nextId++;
        const promise = new Promise<T>((resolve, reject) => {
            this.pending.set(id, { kind, resolve, reject });
        });
        const fail = (e: unknown) => {
            const p = this.pending.get(id);
            if (!p) return;
            this.pending.delete(id);
            p.reject(new EngineError(p.kind, {
                kind: 'engine_error',
                message: e instanceof Error ? e.message : String(e),
            }));
        };
        if (this.closed) {
            // The handle is freed — enqueue would throw 'null pointer passed
            // to rust'. Reject fast so stale callers (an old mount's pending
            // continuations) fail their await, not the page.
            fail(new Error('engine closed'));
            return promise;
        }
        try {
            this.handle.enqueue(id, kind, payload, bytes);
        } catch (e) {
            // A synchronous throw (freed handle, wedged instance) means the
            // request never landed: reject rather than leak it pending.
            fail(e);
            return promise;
        }
        this.armDrain();
        return promise;
    }

    /** Fire-and-forget path: for pointer-frequency mutations. Routes rejections
     *  to {@link reportEngineError} instead of a bare `void`, so a failed
     *  enqueue is logged rather than silently dropped. Submission order is
     *  preserved regardless of `postFF`/`request` interleaving (single FIFO). */
    #postFF(kind: RequestKind, payload: object = {}, bytes?: Uint8Array): void {
        this.#request(kind, payload, bytes).catch(reportEngineError);
    }

    /** Render a frame. Drains the FIFO under render's borrow, resolves those
     *  results, and returns the frame status (`needsMore` + the frame/thumbnail
     *  counters that used to be separate borrowing reads). `busy` is true when a
     *  re-entrant render couldn't get the borrow, so caller must not reschedule. */
    render(timeSecs: number): FrameStatus {
        if (this.closed) throw new Error('engine closed');
        let status: FrameStatus;
        try {
            status = this.handle.render(timeSecs) as FrameStatus;
        } catch (e) {
            this.#rejectAllPending(e);
            throw e;
        }
        if (!status.busy && status.results) this.resolveResults(status.results);
        return status;
    }

    /** Awaitable GPU-queue barrier for replay pacing: resolves once every
     *  command buffer submitted so far finishes on the GPU timeline — the
     *  point where deferred texture frees actually land. An rAF yield only
     *  lets the JS side breathe; it retires nothing. Off-FIFO: resolves at
     *  once on a closed engine rather than awaiting a dead queue forever. */
    drainQueue(): Promise<void> {
        if (this.closed) return Promise.resolve();
        return this.handle.drainQueue();
    }

    /** Queue an `ImageBitmap` frame upload for a camera-style void. The one
     *  engine op that can't cross the serialized protocol (an `ImageBitmap`
     *  isn't JSON) is still deferred, applied at the next drain/render. The
     *  bridge closes the bitmap once the copy is recorded. */
    uploadVoidExternalImage(layerId: number, bitmap: ImageBitmap): void {
        if (this.closed) {
            bitmap.close();
            return;
        }
        this.handle.upload_void_external_image(layerId, bitmap);
    }

    /** GPU-native `api.pasteImage`: paste a new raster layer whose pixels come
     *  from an `ImageBitmap` via `copyExternalImageToTexture` — no
     *  `getImageData` readback, so the paste survives browsers that randomize
     *  canvas extraction (Firefox-family resistFingerprinting). Resolves
     *  `{ id }` like `api.pasteImage`; the bridge closes `bitmap` after the
     *  copy is recorded. `req` is `pasteImage`'s payload minus the pixels. */
    pasteImageExternal(
        req: { width: number; height: number; offset_x: number; offset_y: number; active_layer_id: number },
        bitmap: ImageBitmap,
    ): Promise<{ id: number }> {
        if (this.closed) {
            bitmap.close();
            return Promise.reject(new Error('engine closed'));
        }
        return this.handle.paste_image_external(req, bitmap) as Promise<{ id: number }>;
    }

    /** Engine-side default thumbnail dimension (compile-time constant; no
     *  engine borrow). The frontend's `THUMB_SIZE` must match. */
    engineDefaultThumbSize(): number {
        return this.handle.engine_default_thumb_size();
    }

    /** Release the underlying wasm handle (wasm-bindgen destructor). Idempotent:
     *  marks the transport closed first so in-flight and future requests reject
     *  cleanly instead of throwing wasm null-pointer traps. */
    free(): void {
        if (this.closed) return;
        this.closed = true;
        this.#rejectAllPending(new Error('engine closed'));
        try {
            this.handle.free();
        } catch {
            // already freed elsewhere — the closed flag is the truth
        }
    }

    private armDrain(): void {
        if (this.drainScheduled) return;
        this.drainScheduled = true;
        this.channel.port2.postMessage(null);
    }

    private runScheduledDrain(): void {
        this.drainScheduled = false;
        // A drain armed before `free()` fires after it: the handle is
        // gone, and draining it is a wasm null-pointer trap. The pending
        // requests were already rejected by `free`.
        if (this.closed) return;
        const hb = (globalThis as any).__darklyHeapProbe?.() ?? 0;
        let out: DrainResult;
        try {
            out = this.handle.drain() as DrainResult;
        } catch (e) {
            // A wedged wasm instance throws on every call. Fail every
            // pending request instead of leaving their promises hanging —
            // callers would otherwise await a dead transport forever.
            this.#rejectAllPending(e);
            reportEngineError(e);
            return;
        }
        const ha = (globalThis as any).__darklyHeapProbe?.() ?? hb;
        if (ha - hb > 50e6) console.log(`[heap] drain +${((ha - hb) / 1e6) | 0}MB → ${(ha / 1e6) | 0}MB`);
        if (out.busy) {
            // Render holds the borrow; try again on the next macrotask.
            this.armDrain();
            return;
        }
        if (out.results) this.resolveResults(out.results);
    }

    /// Reject every in-flight request with the same failure — used when the
    /// engine itself is unreachable (wasm abort), where no request can ever
    /// produce a result to resolve against.
    #rejectAllPending(e: unknown): void {
        if (this.pending.size === 0) return;
        const message = e instanceof Error ? e.message : String(e);
        for (const [, p] of this.pending) {
            p.reject(new EngineError(p.kind, { kind: 'engine_error', message }));
        }
        this.pending.clear();
    }

    private resolveResults(results: RawResult[]): void {
        for (const r of results) {
            const p = this.pending.get(r.id);
            if (!p) continue;
            this.pending.delete(r.id);
            if (r.error) {
                p.reject(new EngineError(p.kind, r.error));
                continue;
            }
            let value = r.value;
            if (r.bytes !== undefined) {
                // Binary response: attach bytes onto the JSON value (or expose
                // a bare `{ bytes }` when the value is null, e.g. color pick).
                if (value === null || value === undefined) value = { bytes: r.bytes };
                else (value as Record<string, unknown>).bytes = r.bytes;
            }
            p.resolve(value);
        }
    }
}
