/*******************************************************************************
* cinfba 12-bit weight decode (M1 / scheme B, SIMD8 over k-pairs).
*
* Record format (scheme B): one record = 4 consecutive weight rows x 1 k-pair,
* 12 bytes = 3 dwords, matching one dpasw A lane (4 rows x 2 k = 16 B out).
*
* Source layout (see probe/gemmstone/cinfba/cinfba_schemeB.hpp): tile-major,
* and field-major (SoA) inside each 96 B group window:
*   dwords 0..7   = lo_x of the 8 k-pairs
*   dwords 8..15  = lo_y of the 8 k-pairs
*   dwords 16..23 = code of the 8 k-pairs
* One 96 B group is exactly 3 GRFs, so a group's three fields are three whole
* GRFs and the decode runs its 11 ops on all 8 k-pairs at once.  The
* register layout's *rows* are the stream's dwords and its *columns* are the
* row groups (96 B apart); the tile-major M/k addressing is unchanged from the
* AoS (v1) format, only the host packer changed.
*
* Output: one record writes 4 dwords (rows r0..r3 of one k-pair).  In the
* dpasw A layout one GRF is 8 rows x 1 k-pair, so after decoding 8 k-pairs of
* two 4-row groups (8 rows), output vector r holds row r for all 8 k-pairs and
* dst GRF j is [row0..row7] of k-pair j: a register-region gather <8;1,0> over
* the 8 consecutive output GRFs transposes them for free.
*
* Decode (11 ops / 8 records, docs section 15.2/17):
*   rot  = ror(code, 4)
*   hi0  = (code & 0x87878787) + HrepA
*   hi1  = (rot  & 0x87878787) + HrepB
*   o0   = bitselect(hi0, lo_x) ; t0 = bitselect(lo_x, hi0) ; o1 = ror(t0, 8)
*   o2   = bitselect(hi1, lo_y) ; t1 = bitselect(lo_y, hi1) ; o3 = ror(t1, 8)
* Hrep is a per-group dword holding 4 row centers; until the kernel argument
* is wired up it is a uniform constant (H = 64, ONEDNN_CINFBA_HREP=<hex>
* overrides it for experiments).
*
* Debug hooks: ONEDNN_CINFBA_NOVEC forces the scalar per-record path (for A/B
* testing), ONEDNN_CINFBA_DSTMAP prints the dst GRF mapping check, and the
* older SYNC/ZEROSRC/RAWADDR/RAWMODE/TRACE hooks force the scalar path too
* because they probe individual records.
*******************************************************************************/

GEMMSTONE_NAMESPACE_START

namespace {

// Stream geometry of one 96 B group window (see cinfba_schemeB.hpp).
constexpr int cinfbaRowsPerRecord = 4;
constexpr int cinfbaRecordBytes = 12;
constexpr int cinfbaDwordsPerRecord = 3;
constexpr int cinfbaElemsPerDword = 8;      // u4 nibbles per dword
constexpr int cinfbaBytesPerK = cinfbaRowsPerRecord * (cinfbaRecordBytes / 2);
constexpr int cinfbaElemsPerK = cinfbaBytesPerK * 2;       // u4 elements per k
constexpr int cinfbaRowsPerTile = 16;      // rows per record tile (stream is tile-major)
constexpr int cinfbaGroupWindowBytes = 96;  // 8 records * 12 B
constexpr int cinfbaElemsPerGroupWindow = cinfbaGroupWindowBytes * 2;
constexpr int cinfbaGroupWindowRecords = 8; // k-pairs per 16-k window
constexpr int cinfbaFieldDwords = 8;        // dwords per field in the SoA group
constexpr int cinfbaFieldBytes = cinfbaFieldDwords * 4;    // 32 B

// Read a JIT-time constant controlling the decode; only used by the research path.
// H (the 8-slot exponent window center).  Per *tensor*, not global: the packer picks it
// and records it in the container header, the kernel gets it through the strategy
// (`ch<N>` token, docs/CINFBA_ESCAPE_PLAN.md section 6.9).  The env var is only a
// debugging fallback for hand-built streams.
static uint32_t cinfbaHrep(const GEMMStrategy &strategy)
{
    if (strategy.cinfbaH) {
        uint32_t h = strategy.cinfbaH;
        return h | (h << 8) | (h << 16) | (h << 24);
    }
    const char *s = getenv("ONEDNN_CINFBA_HREP");
    return s ? uint32_t(strtoul(s, nullptr, 0)) : 0x40404040u;
}

}

// Build the cinfba A source layout (see the file header):
//   rows   = dwords of one 16-k window's stream (one record = 3 rows),
//   blocks = 8 rows x 1 dword = 32 B = one GRF, 8 addresses at 4-byte stride,
//   offsetC carries the row group (96 B per group inside a window).
static RegisterLayout cinfbaSourceLayout(HW hw, Type T, int rows, int kaLoad,
                                         const MatrixAddressing &atype, const MatrixAddressingStrategy &astrategy)
{
    constexpr int dwordsPerBlock = 8;                       // 32 B = one GRF
    constexpr int bytesPerBlock = dwordsPerBlock * 4;

    if (rows % cinfbaRowsPerRecord)
        stub("cinfba: A row count must be a multiple of 4");
    int groups = rows / cinfbaRowsPerRecord;
    int windowDwords = (kaLoad / 2) * cinfbaDwordsPerRecord;
    if (windowDwords % dwordsPerBlock) {
        if (getenv("ONEDNN_CINFBA_DUMP"))
            std::cerr << "[cinfba] bad window: rows=" << rows << " kaLoad=" << kaLoad
                      << " groups=" << (rows / cinfbaRowsPerRecord)
                      << " windowDwords=" << windowDwords << std::endl;
        stub("cinfba: A k window must cover whole 32-byte blocks");
    }

    std::vector<RegisterBlock> blocks;
    int offsetBytes = 0;
    // LSC block form: the three 32 B fields of a group are contiguous, so load them as
    // one 64 B message (lo_x + lo_y) plus one 32 B message (code) - 2 requests per
    // 96 B instead of 3, which is what bf16's A copy costs (docs section 32.11).
    // ONEDNN_CINFBA_BLK64=0 restores the one-message-per-field form for A/B testing.
    // NB: 64 B blocks measured slower (3.71 vs 3.49 ms): the 96 B group stride means
    // every other 64 B block straddles a 64 B sector.  Off by default; the env keeps
    // the experiment reproducible.
    static const bool block64 = getenv("ONEDNN_CINFBA_BLK64") && atoi(getenv("ONEDNN_CINFBA_BLK64"));
    const bool lscBlock = (astrategy.accessType == AccessType::Block && astrategy.newDP);
    if (lscBlock) {
        // A wide slice (8 rows = 2 record groups = 192 B) is a multiple of 64 B, so it
        // is read as 3 x 64 B messages instead of 6 x 32 B: same bytes, half the
        // messages (docs section 32.15).  4-row slices keep 32 B messages, because
        // 96 B is not a multiple of 64 B and 64 B messages would straddle sectors.
        const int sliceDwords = windowDwords * groups;   // the whole thread slice
        const int msgDwords = (sliceDwords % 16 == 0) ? 16 : dwordsPerBlock;
        for (int d = 0; d < sliceDwords; d += msgDwords) {
            auto blk = RegisterBlock::tryCreate(hw, T, msgDwords, cinfbaElemsPerDword, atype, astrategy);
            if (!blk)
                stub("cinfba: could not create A record block");
            blk.nr = msgDwords;
            blk.nc = cinfbaElemsPerDword;
            blk.offsetR = 0;
            // V2 stream (96 B groups contiguous): the message starts at its byte
            // offset inside the slice; the coop base adds the slice offset.
            blk.offsetC = d * 4 * 2;
            blk.offsetBytes = offsetBytes;
            blk.colMajor = false;
            blk.crosspack = 1;
            blk.ld = cinfbaElemsPerDword;
            blk.simdSize = 1;                                    // one address per message
            blk.ebytes = 4;
            blk.count = msgDwords;                               // consecutive dwords
            blk.extra = 0;
            blk.addrShift = 0;
            blk.msgRegs = 0;
            blk.calcBytes(T);
            if (blk.bytes != msgDwords * 4)
                stub("cinfba: unexpected A record block size");
            offsetBytes += blk.bytes;
            blocks.push_back(blk);
        }
        return RegisterLayout(T, atype, astrategy, std::move(blocks));
    }
    for (int g = 0; g < groups; ++g)
        for (int d = 0; d < windowDwords; d += dwordsPerBlock) {
            auto blk = RegisterBlock::tryCreate(hw, T, dwordsPerBlock, cinfbaElemsPerDword, atype, astrategy);
            if (!blk)
                stub("cinfba: could not create A record block");
            blk.offsetR = d;                                    // dword index inside the window
            blk.offsetC = cinfbaElemsPerGroupWindow * g;        // row group inside the window (96 B)
            blk.offsetBytes = offsetBytes;
            blk.colMajor = false;
            blk.crosspack = 1;
            blk.ld = cinfbaElemsPerDword;
            if (astrategy.accessType == AccessType::Block && astrategy.newDP) {
                // Block form (A through the SLM producer): one 32 B record block is
                // 8 consecutive stream dwords, i.e. a single LSC block message
                // (D32 x 8) instead of 8 scattered 4 B addresses.  That is what bf16's
                // A copy costs, and the scattered form was ~28% more per k window
                // (docs section 32.4/32.9).
                blk.nr = dwordsPerBlock;
                blk.nc = cinfbaElemsPerDword;
                blk.ld = cinfbaElemsPerDword;
                blk.simdSize = 1;               // one address per 32 B block
                blk.ebytes = 4;
                blk.count = dwordsPerBlock;     // ... reading 8 consecutive dwords
                blk.extra = 0;
                blk.addrShift = 0;
                blk.msgRegs = 0;
            }
            blk.calcBytes(T);
            if (blk.bytes != bytesPerBlock)
                stub("cinfba: unexpected A record block size");
            offsetBytes += blk.bytes;
            blocks.push_back(blk);
        }
    return RegisterLayout(T, atype, astrategy, std::move(blocks));
}

static void dumpCinfbaLayout(const char *name, const RegisterLayout &l, const GRFMultirange &regs)
{
    auto &a = l.addressing();
    std::cerr << "[cinfba] " << name << " T=" << int(l.type()) << " rows=" << l.rows() << " cols=" << l.cols()
              << " cm=" << l.colMajor() << " blocks=" << l.blocks() << " regs=" << l.regs()
              << " nregs=" << regs.getLen()
              << " layout=" << int(a.layout) << " pack=" << a.packSize << " panel=" << int(a.panelLength)
              << " tileR=" << a.tileR << " tileC=" << a.tileC << " xp=" << int(a.crosspack)
              << " align=" << int(a.alignment) << std::endl;
    for (int b = 0; b < std::min(l.blocks(), 8); ++b) {
        auto &blk = l[b];
        std::cerr << "   [" << b << "] nr=" << blk.nr << " nc=" << blk.nc
                  << " oR=" << blk.offsetR << " oC=" << blk.offsetC
                  << " oB=" << blk.offsetBytes << " bytes=" << blk.bytes
                  << " simd=" << int(blk.simdSize) << " eb=" << int(blk.ebytes)
                  << " cnt=" << int(blk.count) << " extra=" << int(blk.extra)
                  << " cm=" << int(blk.colMajor) << " xp=" << int(blk.crosspack)
                  << " comp=" << int(blk.component) << " aM=" << blk.offsetAddr
                  << " ld=" << blk.ld << std::endl;
    }
}

// Per-record escape gather (docs/CINFBA_ESCAPE_PLAN.md).  An escape record's 12 B
// are a sentinel: code = 0xFFFFFFFF and the low 16 bits of lo_x hold the global
// index of the record's 16 B value slot in the sidecar that follows the record
// stream in the A buffer.  One slot is exactly the four dst dwords of a row
// group, so the fix-up is 4 dword gathers into the destination rows themselves.
// Lanes without a sentinel never take the branch, and the gathers are masked to
// the escaped lanes, so a stream without escapes costs one cmp + one branch per
// group and no memory traffic at all.
struct CinfbaEscapeScratch {
    GRF addr;               // per-lane sidecar address (dword offset for a surface, uq for A64)
    GRF addrHi;             // high dwords of the per-lane address (A64 only)
    GRF mask;               // per-lane sentinel mask (0 / 0xFFFFFFFF)
    GRF val0, val1;         // gathered dwords, two rows per wait (see the merge below)
    GRF stash;              // the borrowed flag's saved value (dword 0, never reused)
    bool a64 = false;
    bool owns[6] = {};
    bool valid = false;
};

// The escape fix-up lives in the k loop, where both register budgets are already
// exhausted: it reuses dead decode temporaries (`spare`) instead of allocating, and
// borrows flag f0 -- all four flags are claimed, and f0.0 carries the k loop's exit
// condition *across* the loop body -- stashing it in a dead dword and restoring it
// after the branch.  The stash slot is never reused: ngen's Gen12 encoder drops the
// subregister offset on moves to/from a flag ARF, so it has to be dword 0.
static CinfbaEscapeScratch allocCinfbaEscape(bool esc, bool a64, GEMMState &state,
                                             const GRF *spare, int nspare)
{
    CinfbaEscapeScratch s;
    if (!esc) return s;
    s.a64 = a64;
    int next = 0;
    auto take = [&](GRF &dst) {
        if (next < nspare) dst = spare[next++];
        else { dst = state.ra.alloc(); s.owns[&dst - &s.addr] = true; }
    };
    if (a64) {
        auto r = state.ra.try_alloc_range(2);
        if (!r.isValid()) throw out_of_registers_exception();
        s.addr = r[0];
        s.addrHi = r[1];
    } else
        take(s.addr);
    take(s.mask);
    take(s.val0);
    take(s.val1);
    take(s.stash);
    s.valid = true;
    return s;
}

static void releaseCinfbaEscape(CinfbaEscapeScratch &s, GEMMState &state)
{
    if (!s.valid) return;
    GRF *regs[6] = {&s.addr, &s.addrHi, &s.mask, &s.val0, &s.val1, &s.stash};
    for (int i = 0; i < 6; ++i)
        if (s.owns[i]) state.ra.safeRelease(*regs[i]);
    s.valid = false;
}

template <HW hw>
void Generator<hw>::decodeCinfba(const RegisterLayout &layoutSrc, const RegisterLayout &layoutDst,
                                 const GRFMultirange &src, const GRFMultirange &dst,
                                 int h, int kab_load, int kab_repack,
                                 const GEMMProblem &problem, const GEMMStrategy &strategy,
                                 GEMMState &state)
{
    const bool dbgTrace = getenv("ONEDNN_CINFBA_TRACE") != nullptr;
    const bool dbgRaw = getenv("ONEDNN_CINFBA_RAWMODE") != nullptr;

    if (getenv("ONEDNN_CINFBA_LDDBG"))
        std::cerr << "[dec] h=" << h << " srcGRF=" << (src.getLen() ? src[0].getBase() : -1)
                  << " dstGRF=" << (dst.getLen() ? dst[0].getBase() : -1)
                  << " srcLen=" << src.getLen() << " dstLen=" << dst.getLen() << std::endl;
    if (getenv("ONEDNN_CINFBA_DUMP")) {
        std::cerr << "[cinfba] decode h=" << h << " kab_load=" << kab_load << " kab_repack=" << kab_repack
                  << " unrollM=" << strategy.unroll[LoopM] << " unrollN=" << strategy.unroll[LoopN]
                  << " GRFs=" << strategy.GRFs << " GRFbytes=" << GRF::bytes(hw)
                  << " hrep=0x" << std::hex << cinfbaHrep(strategy) << std::dec << std::endl;
        dumpCinfbaLayout("src", layoutSrc, src);
        dumpCinfbaLayout("dst", layoutDst, dst);
    }

    if (layoutSrc.blocks() == 0 || layoutDst.blocks() == 0) return;

    // cinfba escape (docs/CINFBA_ESCAPE_PLAN.md): the sidecar base is a JIT-time
    // constant past the record stream, computed once in gemm_setup.  Without it
    // (stateful A, or the strategy flag off) the decode is escape-unaware -- fine
    // for a stream that has no sentinel records, wrong otherwise.
    // NB: the decode is handed a *sliced* layout, whose addressing strategy is not
    // the A one (its base is invalid), so take A's addressing from the strategy.
    const bool esc = strategy.cinfbaEsc && state.cinfbaEscBase.isValid();

    // The escape values live in the *global* A buffer.  When A is staged through SLM,
    // gemmAccumulateCSetup rewrites strategy.A to describe the SLM consumer side
    // (base = ModelSLM) and the global addressing lives in state.Ai_strategy -- taking
    // the base from strategy.A there emitted `send.slm` and gathered other data / zeros
    // (measured: the 32x32 + cab4x2 producer config, sentinel columns all wrong).
    const MatrixAddressingStrategy &aGlobal = strategy.slmA ? state.Ai_strategy : strategy.A;
    if (esc && getenv("ONEDNN_CINFBA_ESCDBG"))
        std::cerr << "[esc] aglobal base model=" << int(aGlobal.base.getModel())
                  << " (A " << int(strategy.A.base.getModel()) << ", slmA=" << int(strategy.slmA)
                  << ") a64=" << int(aGlobal.base.getModel() == ModelA64) << std::endl;

    // Debug: serialize with all outstanding memory ops before decoding, to tell a
    // missing SWSB wait apart from a data/addressing bug.
    if (getenv("ONEDNN_CINFBA_SYNC")) syncall();

    // Debug: wipe the A source buffer before decoding, so a raw-dword probe tells
    // whether the load actually wrote a given dword or it is just stale.
    if (getenv("ONEDNN_CINFBA_ZEROSRC")) zeroMatrix(src, strategy);

    // bfn ctrl for bitselect(a, b) = (a & c) | (b & ~c).
    const uint8_t csel = getBFNCtrl([](uint8_t a, uint8_t b, uint8_t c) {
        return uint8_t((a & c) | (b & ~c));
    });

    // Groups: the slice covers ma_slm/4 record groups (dst rows / 4), each one
    // 3 contiguous GRFs of data (lo_x, lo_y, code), so group g's register base is
    // 96*g however the loads are chunked.
    const int groups = std::max(1, int(layoutDst.rows()) / cinfbaRowsPerRecord);
    std::vector<int> groupBases(groups, 0);
    for (int g = 0; g < groups; ++g)
        groupBases[g] = 3 * 32 * g;
    const int grfsPerGroup = 3;

    // One record = 3 dwords = 2 k.  ha is the k offset of this repack step
    // inside the load window (nonzero when the repack cadence is shorter than
    // ka_load, e.g. in the k remainder), so both the record index inside the
    // window and the destination column carry it.
    int ha = (kab_load > 0) ? (h % kab_load) : 0;
    int kPairs = std::max(kab_repack, 2) / 2;

    // ------------------------------------------------------------------
    // Vectorized path: full 16-k window (8 k-pairs), 4 row groups.  Needs the
    // source to be 12 sequential 32 B blocks (one per (group, field)) and the
    // dpasw A layout to be 8 rows x 1 k-pair per GRF (checked below).
    // ------------------------------------------------------------------
    // The vectorized path decodes one 8-row slice (= two 4-row record groups) per
    // pass.  Consumer-side windows are 16 rows (2 passes, 12 source blocks); the SLM
    // producer handles a cooperative 8-row slice (1 pass, 6 source blocks).
    const int vecPairs = (groups + 1) / 2;
    bool vec = !getenv("ONEDNN_CINFBA_NOVEC") && !getenv("ONEDNN_CINFBA_RAWMODE")
            && !getenv("ONEDNN_CINFBA_RAWADDR") && !dbgTrace
            && ha == 0 && kPairs == cinfbaGroupWindowRecords
            && (groups == 1 || groups == 2 || groups == 4)
            && (layoutSrc.blocks() == 3 * groups || layoutSrc.blocks() == 2 * groups
                    || layoutSrc.blocks() == groups)
            && (groups == 1 || layoutDst.rows() >= 8 * vecPairs);
    // NB: the decode gets an unlinked copy of the layout (simdSize is zeroed there),
    // so only the block positions are checked.  Two shapes are legal: one 32 B
    // message per field (3 blocks/group) or 64 B + 32 B (2 blocks/group).
    {
        auto &srcStrategy = layoutSrc.addressingStrategy();
        const bool lscForm = (srcStrategy.accessType == AccessType::Block && srcStrategy.newDP);
        if (lscForm) {
            // LSC block messages must tile the slice: contiguous GRFs, 32 or 64 B
            // each, one address per message, each at its own byte offset inside the
            // (96 B per group) stream.
            int regOff = 0;
            for (int b = 0; vec && b < layoutSrc.blocks(); ++b) {
                auto &blk = layoutSrc[b];
                if (blk.offsetBytes != regOff || (blk.bytes != 32 && blk.bytes != 64)
                        || blk.offsetC != regOff * 2
                        || blk.simdSize != 1 || blk.ebytes != 4)
                    vec = false;
                regOff += blk.bytes;
            }
            if (vec && regOff != 96 * groups) vec = false;
        } else {
            // Legacy scattered form (cb4 path): 8 x 4 B addresses per 32 B block.
            for (int b = 0; vec && b < layoutSrc.blocks(); ++b)
                if (layoutSrc[b].offsetBytes != 32 * b || layoutSrc[b].bytes != 32) vec = false;
        }
    }

    bool rowMajorDst = false;
    int rowMajorBase = -1;
    if (vec && groups <= 2) {
        // Is the staging layout row-major (row r = one GRF with its 8 k-pair dwords)?
        // That is exactly what the SIMD8 decode produces, so the "transpose" becomes a
        // plain GRF copy - for the 4-row (1 group) and 8-row (2 groups) producer
        // slices alike (docs sections 32.10/32.15).
        rowMajorDst = true;
        rowMajorBase = layoutDst.find(0, 0, dst).getBase();
        for (int r = 0; r < cinfbaRowsPerRecord * groups && rowMajorDst; ++r)
            for (int j = 0; j < 8 && rowMajorDst; ++j) {
                auto s = layoutDst.find(r, 2 * j, dst);
                rowMajorDst = (s.getBase() == rowMajorBase + r) && (s.getOffset() == 2 * j);
            }
    }

    GRF vecDst[2];
    const char *vecWhy = "ok";
    for (int p = 0; vec && !rowMajorDst && groups > 1 && p < std::min(vecPairs, 2); ++p) {
        int base = layoutDst.find(8 * p, 0, dst).getBase();
        for (int j = 0; vec && j < 8; ++j)
            for (int r = 0; vec && r < 8; ++r) {
                auto s = layoutDst.find(8 * p + r, 2 * j, dst);
                if (s.getBase() != base + j || s.getOffset() != 2 * r) {
                    vec = false;
                    vecWhy = "dst map";
                    if (getenv("ONEDNN_CINFBA_DSTMAP"))
                        std::cerr << "[cinfba] dst mismatch p=" << p << " r=" << r << " j=" << j
                                  << " base=" << s.getBase() << "(want " << base + j
                                  << ") off=" << s.getOffset() << "(want " << 2 * r << ")" << std::endl;
                }
            }
        vecDst[p] = GRF(base);
    }
    if (getenv("ONEDNN_CINFBA_DSTMAP"))
        std::cerr << "[cinfba] vec=" << int(vec) << " why=" << vecWhy << " groups=" << groups
                  << " kPairs=" << kPairs << " ha=" << ha
                  << " srcBlocks=" << layoutSrc.blocks() << " dstRows=" << layoutDst.rows() << std::endl;
    if (!vec && getenv("ONEDNN_CINFBA_DSTMAP")) {
        for (int b = 0; b < std::min(12, layoutSrc.blocks()); ++b)
            std::cerr << "[cinfba] srcb " << b << " oB=" << layoutSrc[b].offsetBytes
                      << " simd=" << int(layoutSrc[b].simdSize)
                      << " load=" << int(layoutSrc[b].isLoadBlock()) << std::endl;
    }

    GRFRange outRangeStore;
    bool directDst = rowMajorDst && getenv("ONEDNN_CINFBA_DIRECTSTORE");
    int directBase = rowMajorBase;
    if (vec) {
        if (getenv("ONEDNN_CINFBA_DSTMAP"))
            std::cerr << "[cinfba] rowMajorDst=" << int(rowMajorDst) << " base=" << rowMajorBase
                      << " direct=" << int(directDst) << std::endl;
        if (!directDst) {
            // One contiguous 8-GRF range is required: the dst transpose reads one
            // dword from each of the 8 row vectors with a <8;1,0> region.
            outRangeStore = state.ra.try_alloc_range(8);
            if (!outRangeStore.isValid()) vec = false;
        }
    }

    // Ablation knobs (research only, results are wrong under them): split the
    // kernel's time into "load + dpas" (NODECODE), "store transpose" (NOSTORE) and
    // the decode ALU (NOALU).  docs section 29.
    const bool ablateNoStore = getenv("ONEDNN_CINFBA_NOSTORE") != nullptr;
    const bool ablateNoAlu = getenv("ONEDNN_CINFBA_NOALU") != nullptr;
    if (vec && getenv("ONEDNN_CINFBA_NODECODE")) {
        state.ra.safeRelease(outRangeStore);
        return;
    }

    // Escape fix-up for the group just decoded (docs/CINFBA_ESCAPE_PLAN.md): a
    // record whose code dword is all ones is a sentinel -- lo_x's low 16 bits index
    // its 16 B value slot in the sidecar that follows the record stream, and one
    // slot is exactly rows 0..3 of that record's k-pair.  The gathers are masked to
    // the escaped lanes and write the destination rows directly, so a group without
    // a sentinel costs one cmp + one branch and touches no memory.
    // `simd` is the number of records decoded per instruction (8 in the vectorized
    // path, 1 in the scalar path); dstRow[r] is the dword register the decode wrote
    // row r of the group to.
    CinfbaEscapeScratch escScratch;
    const bool escA64 = (aGlobal.base.getModel() == ModelA64);
    auto emitEscape = [&](const RegData &lox, const RegData &code, int simd, const RegData (&dstRow)[4]) {
        static const int stage = getenv("ONEDNN_CINFBA_ESCSTAGE") ? atoi(getenv("ONEDNN_CINFBA_ESCSTAGE")) : 3;
        if (!escScratch.valid || stage < 1) return;
        auto mod = InstructionModifier(simd);
        auto flag = f0[0];
        // All four flags are claimed and f0.0 carries the k loop's exit condition
        // across the loop body, so borrow f0 for the compare only: stash it in a dead
        // dword, restore it right after the branch.  (The stash has to be dword 0 --
        // ngen's Gen12 encoder drops the subregister offset on flag ARF moves.)
        mov(1, escScratch.stash.ud(), f0.ud());
        cmp(mod | eq | flag, code, uint32_t(0xFFFFFFFF));
        if (stage >= 2) {
            // `if_` + `mark` + `endif`, i.e. what gemmstone itself uses for divergent
            // blocks (row_column_sums.cxx, matrix_access.cxx): the hardware reduces the
            // per-lane predicate, so the ~97% of groups without a sentinel jump over the
            // whole body and the rare path runs with only the escaped lanes active.
            // Two earlier attempts are dead ends (docs/CINFBA_ESCAPE_PLAN.md section 6.8):
            //  * `if_(8|flag, lSkip)` *without* `endif()` -- the mask pushed for every
            //    group whose body ran is never popped, so the k loop's mask stack
            //    overflows and the kernel hangs as soon as one record has a sentinel.
            //    (This, not `if` itself, was the round-1 "if hangs" result.)
            //  * `jmpi`: a jmpi is exec size 1, so the eight flag bits have to become one
            //    uniform condition first, and none of the cheap ways work on XeHPC --
            //    PRED_CTRL is 2 bits there (None/Normal/anyv/allv), so all8h encodes as
            //    Normal and the branch tests lane 0 only (measured: escapes only got
            //    fixed when lane 0 happened to be a sentinel); allv/anyv on a 1-wide
            //    jmpi do not reduce over the 8 bits either; and reading f0 back into a
            //    GRF is not scoreboarded by ngen (arfNeedsSync covers only ce/cr/sr), so
            //    it races with the compare -- some groups fixed up, others did not.
            Label lSkip;
            if_(mod | flag, lSkip);
            if (stage >= 3) {
                // mask = 0xFFFFFFFF iff code is the sentinel
                add(simd, escScratch.mask.ud(), code, 1);       // 0 iff sentinel
                lzd(simd, escScratch.mask.ud(), escScratch.mask.ud());
                shr(simd, escScratch.mask.ud(), escScratch.mask.ud(), 5);   // 1 iff sentinel
                shl(simd, escScratch.mask.ud(), escScratch.mask.ud(), 31);
                asr(simd, escScratch.mask.d(), escScratch.mask.d(), 31);    // 0xFFFFFFFF iff sentinel
                and_(simd, escScratch.addr.ud(), lox, escScratch.mask.ud());
                shl(simd, escScratch.addr.ud(), escScratch.addr.ud(), 4);
                if (escA64) {
                    // 64-bit base + 32-bit byte offset, carry folded into the high dword
                    add(simd | ov | flag, escScratch.addr.ud(0)(2), escScratch.addr.ud(0)(2),
                        state.cinfbaEscBase.ud(0)(0, 1, 0));
                    mov(simd, escScratch.addr.ud(1)(2), state.cinfbaEscBase.ud(1)(0, 1, 0));
                    add(simd | flag, escScratch.addr.ud(1)(2), escScratch.addr.ud(1)(2), 1);
                } else
                    // Surface (BTS/SS/BSS): A itself is a 32-bit offset inside the
                    // surface, so the sidecar is just a bigger offset.
                    add(simd, escScratch.addr.ud(), state.cinfbaEscBase.ud()(0, 1, 0),
                        escScratch.addr.ud());
                // Gather one dword per row and merge it per lane:
                //   dst = bitselect(val, dst, mask) = (val & mask) | (dst & ~mask)
                // One bfn does what xor/and/xor did, which also frees the merge temporary
                // and lets two gathers share a single wait.  The wait chain -- not the
                // issue cost -- is what the ~2.6% of groups carrying a sentinel pay for
                // (docs section 6.8.6: escape streams are ~5.5% slower than the synthetic
                // ones at the same shape), so halving it is the point here.
                for (int r = 0; r < cinfbaRowsPerRecord; r += 2) {
                    if (r) add(simd, escScratch.addr.ud(), escScratch.addr.ud(), 4);
                    load(simd, escScratch.val0, DataSpecLSC(DataSizeLSC::D32)(1) | aGlobal.cachingR,
                         aGlobal.base, GRFDisp(escScratch.addr, 0));
                    add(simd, escScratch.addr.ud(), escScratch.addr.ud(), 4);
                    load(simd, escScratch.val1, DataSpecLSC(DataSizeLSC::D32)(1) | aGlobal.cachingR,
                         aGlobal.base, GRFDisp(escScratch.addr, 0));
                    // ngen's auto-SWSB does not insert a wait between these sends and the
                    // merges that read their destinations (verified in the dumped kernel:
                    // the consumers carry dependency tags but no SBID wait and no sync), so
                    // the gathered dwords were read stale.  syncall() is `sync.allwr`, which
                    // covers stores, not load responses -- a gather needs `sync.allrd`.
                    if (hw == HW::Gen12LP) sync.allrd(SWSB(1));
                    else if (hw >= HW::XeHP) sync.allrd(SWSB<AllPipes>(1));
                    bfn(simd, csel, dstRow[r],     escScratch.val0.ud(), dstRow[r],     escScratch.mask.ud());
                    bfn(simd, csel, dstRow[r + 1], escScratch.val1.ud(), dstRow[r + 1], escScratch.mask.ud());
                }
            }
            mark(lSkip);
            endif(mod);                             // pop the mask pushed by `if`
        }
        mov(1, f0.ud(), escScratch.stash.ud());
    };

    if (vec) {
        auto maskAlloc = state.ra.alloc();     // 0xFF00FF00 per lane
        auto mask87Alloc = state.ra.alloc();   // 0x87878787 per lane
        auto hrepAlloc = state.ra.alloc();     // H per lane
        auto rotAlloc = state.ra.alloc();
        auto hi0Alloc = state.ra.alloc();
        auto hi1Alloc = state.ra.alloc();
        auto t0Alloc = state.ra.alloc();
        auto t1Alloc = state.ra.alloc();
        auto outRange = outRangeStore;
        {
            const GRF spare[5] = {rotAlloc, hi0Alloc, hi1Alloc, t0Alloc, t1Alloc};
            escScratch = allocCinfbaEscape(esc, escA64, state, spare, 5);
        }

        mov(8, maskAlloc.ud(), 0xFF00FF00u);
        mov(8, mask87Alloc.ud(), 0x87878787u);
        mov(8, hrepAlloc.ud(), cinfbaHrep(strategy));

        for (int p = 0; p < vecPairs; ++p) {
            for (int hh = 0; hh < 2; ++hh) {
                int g = 2 * p + hh;
                if (g >= groups) break;
                auto lox  = src[grfsPerGroup * g + 0].ud();
                auto loy  = src[grfsPerGroup * g + 1].ud();
                auto code = src[grfsPerGroup * g + 2].ud();
                int orow = directDst ? (directBase + 4 * hh) : (outRange.getBase() + 4 * hh);

                if (ablateNoAlu) {
                    // Ablation: keep the store traffic, drop the 11-op decode.
                    mov(8, GRF(orow + 0).ud(), lox);
                    mov(8, GRF(orow + 1).ud(), lox);
                    mov(8, GRF(orow + 2).ud(), loy);
                    mov(8, GRF(orow + 3).ud(), loy);
                } else {
                ror(8, rotAlloc.ud(), code, 4);
                and_(8, hi0Alloc.ud(), code, mask87Alloc.ud());
                add(8, hi0Alloc.ud(), hi0Alloc.ud(), hrepAlloc.ud());
                and_(8, hi1Alloc.ud(), rotAlloc.ud(), mask87Alloc.ud());
                add(8, hi1Alloc.ud(), hi1Alloc.ud(), hrepAlloc.ud());

                bfn(8, csel, GRF(orow + 0).ud(), hi0Alloc.ud(), lox, maskAlloc.ud());
                bfn(8, csel, t0Alloc.ud(), lox, hi0Alloc.ud(), maskAlloc.ud());
                ror(8, GRF(orow + 1).ud(), t0Alloc.ud(), 8);
                bfn(8, csel, GRF(orow + 2).ud(), hi1Alloc.ud(), loy, maskAlloc.ud());
                bfn(8, csel, t1Alloc.ud(), loy, hi1Alloc.ud(), maskAlloc.ud());
                ror(8, GRF(orow + 3).ud(), t1Alloc.ud(), 8);
                }
                {
                    RegData escDst[4] = {GRF(orow + 0).ud(), GRF(orow + 1).ud(),
                                         GRF(orow + 2).ud(), GRF(orow + 3).ud()};
                    emitEscape(lox, code, 8, escDst);
                }
            }
            // dst GRF j = [row0..row7] of k-pair j.  A register region with a
            // vertical stride would transpose this in 8 movs, but DG2 wraps region
            // addresses at 64 B (2 GRFs) - measured with a calibration kernel - so a
            // region can move at most 2 rows per instruction and was slower than
            // plain dword moves.  Store one dword per (row, k-pair) instead.
            if (!ablateNoStore && !directDst) {
                if (rowMajorDst) {
                    // Row-major staging layout: the "transpose" is a plain copy.  The
                    // granularity matters (docs 32.10): wide copies cut instructions but
                    // make the SLM store wait for the whole group, so keep it tunable.
                    static const int gran = getenv("ONEDNN_CINFBA_STOREGRAN")
                                          ? atoi(getenv("ONEDNN_CINFBA_STOREGRAN")) : 8;
                    for (int r = 0; r < cinfbaRowsPerRecord * groups; ++r) {
                        if (gran >= 8)
                            mov(8, GRF(rowMajorBase + r).ud(), GRF(outRange.getBase() + r).ud());
                        else if (gran == 4) {
                            mov(4, GRF(rowMajorBase + r).ud(0), GRF(outRange.getBase() + r).ud(0));
                            mov(4, GRF(rowMajorBase + r).ud(4), GRF(outRange.getBase() + r).ud(4));
                        } else if (gran == 2) {
                            for (int q = 0; q < 8; q += 2)
                                mov(2, GRF(rowMajorBase + r).ud(q), GRF(outRange.getBase() + r).ud(q));
                        } else
                            for (int j = 0; j < 8; ++j)
                                mov(1, GRF(rowMajorBase + r).ud(j), GRF(outRange.getBase() + r).ud(j));
                    }
                } else if (groups == 1) {
                    // Generic fallback: dword by dword.
                    for (int r = 0; r < 4; ++r)
                        for (int j = 0; j < 8; ++j)
                            mov(1, layoutDst.find(r, 2 * j, dst).ud(), GRF(outRange.getBase() + r).ud(j));
                } else
                for (int j = 0; j < 8; ++j)
                    for (int r = 0; r < 8; ++r)
                        mov(1, GRF(vecDst[p].getBase() + j).ud(r), GRF(outRange.getBase() + r).ud(j));
            }
        }

        state.ra.safeRelease(outRange);
        releaseCinfbaEscape(escScratch, state);
        state.ra.safeRelease(t1Alloc);
        state.ra.safeRelease(t0Alloc);
        state.ra.safeRelease(hi1Alloc);
        state.ra.safeRelease(hi0Alloc);
        state.ra.safeRelease(rotAlloc);
        state.ra.safeRelease(hrepAlloc);
        state.ra.safeRelease(mask87Alloc);
        state.ra.safeRelease(maskAlloc);
        return;
    }

    // ------------------------------------------------------------------
    // Scalar path: one record at a time (partial window / probes / NOVEC).
    // ------------------------------------------------------------------
    auto hrep = state.ra.alloc_sub<uint32_t>();
    auto mask = state.ra.alloc_sub<uint32_t>();
    auto mask87 = state.ra.alloc_sub<uint32_t>();
    auto rot = state.ra.alloc_sub<uint32_t>();
    auto hi0 = state.ra.alloc_sub<uint32_t>();
    auto hi1 = state.ra.alloc_sub<uint32_t>();
    auto t0 = state.ra.alloc_sub<uint32_t>();
    auto t1 = state.ra.alloc_sub<uint32_t>();
    auto o0 = state.ra.alloc_sub<uint32_t>();
    auto o1 = state.ra.alloc_sub<uint32_t>();
    auto o2 = state.ra.alloc_sub<uint32_t>();
    auto o3 = state.ra.alloc_sub<uint32_t>();
    escScratch = allocCinfbaEscape(esc && !dbgTrace && !dbgRaw, escA64, state, nullptr, 0);

    mov(1, mask, 0xFF00FF00u);
    mov(1, mask87, 0x87878787u);
    mov(1, hrep, cinfbaHrep(strategy));

    // Blocks of one row group share its offsetC; a group's records are back to
    // back in the register file, so record i of a group sits at base + 12*i.
    for (int g = 0; g < groups; ++g) {
        if (cinfbaRowsPerRecord * g >= layoutDst.rows())
            stub("cinfba: source row group outside destination layout");
        int base = groupBases[g];

        if (dbgTrace)
            std::cerr << "[cinfba] group g=" << g << " base=" << base << " kPairs=" << kPairs
                      << " h=" << h << " regBase=" << groupBases[g] << std::endl;

        for (int i = 0; i < kPairs; ++i) {
            int rec = ha / 2 + i;
            int k = ha + 2 * i;                                     // window-relative k index
            int off = base + 4 * rec;                               // lo_x dword of record rec

            if (getenv("ONEDNN_CINFBA_RAWADDR")) {
                // Address probe: write the block's current A address into the dst
                // dword, so the runtime address of each window becomes visible.
                if (i != 0)
                    continue;
                for (int r = 0; r < cinfbaRowsPerRecord; ++r) {
                    auto d = layoutDst.find(cinfbaRowsPerRecord * g + r, k, dst);
                    if (r < int(state.A_addrs.size()))
                        mov(1, d.ud(), state.A_addrs[r][0].ud());
                }
                continue;
            }
            if (dbgRaw) {
                int which = std::min(atoi(getenv("ONEDNN_CINFBA_RAWMODE")) & 7, 2);   // 0=lo_x 1=lo_y 2=code
                // Only record 0 of group 0 unless ONEDNN_CINFBA_RAWALL is set, so
                // probing every dword of the first block stays in bounds.
                int rawG = getenv("ONEDNN_CINFBA_RAWG") ? atoi(getenv("ONEDNN_CINFBA_RAWG")) : 0;
                if (!getenv("ONEDNN_CINFBA_RAWALL") && (g != rawG || i != 0)) continue;
                auto raw = src.sub(hw, (base + which * cinfbaFieldBytes + 4 * rec) / 4, DataType::ud);
                for (int r = 0; r < cinfbaRowsPerRecord; ++r) {
                    auto d = layoutDst.find(cinfbaRowsPerRecord * g + r, k, dst);
                    mov(1, d.ud(), raw);
                }
                continue;
            }

            // GRFMultirange::sub takes an element offset for the given type.
            auto lox  = src.sub(hw, (off + 0) / 4, DataType::ud);
            auto loy  = src.sub(hw, (off + cinfbaFieldBytes) / 4, DataType::ud);
            auto code = src.sub(hw, (off + 2 * cinfbaFieldBytes) / 4, DataType::ud);

            ror(1, rot, code, 4);
            and_(1, hi0, code, mask87);
            add(1, hi0, hi0, hrep);
            and_(1, hi1, rot, mask87);
            add(1, hi1, hi1, hrep);

            bfn(1, csel, o0, hi0, lox, mask);          // [lo_x.b0 hi0.b1 lo_x.b2 hi0.b3]
            bfn(1, csel, t0, lox, hi0, mask);
            ror(1, o1, t0, 8);
            bfn(1, csel, o2, hi1, loy, mask);
            bfn(1, csel, t1, loy, hi1, mask);
            ror(1, o3, t1, 8);

            for (int r = 0; r < cinfbaRowsPerRecord; ++r) {
                if (dbgTrace)
                    std::cerr << "[cinfba]   rec g=" << g << " i=" << i << " r=" << r
                              << " row=" << cinfbaRowsPerRecord * g + r << " k=" << k
                              << " off=" << off << std::endl;
                auto d = layoutDst.find(cinfbaRowsPerRecord * g + r, k, dst);
                auto out = (r == 0) ? o0 : (r == 1) ? o1 : (r == 2) ? o2 : o3;
                mov(1, d.ud(), out);
            }

            if (escScratch.valid) {
                // Same escape fix-up as the vectorized path, one record wide.
                RegData escDst[4];
                for (int r = 0; r < cinfbaRowsPerRecord; ++r)
                    escDst[r] = layoutDst.find(cinfbaRowsPerRecord * g + r, k, dst).ud();
                emitEscape(lox, code, 1, escDst);
            }
        }
    }

    if (dbgTrace)
        std::cerr << "[cinfba] decode done" << std::endl;
    state.ra.safeRelease(hrep); state.ra.safeRelease(mask); state.ra.safeRelease(mask87);
    state.ra.safeRelease(rot); state.ra.safeRelease(hi0); state.ra.safeRelease(hi1);
    state.ra.safeRelease(t0); state.ra.safeRelease(t1);
    state.ra.safeRelease(o0); state.ra.safeRelease(o1);
    state.ra.safeRelease(o2); state.ra.safeRelease(o3);
    releaseCinfbaEscape(escScratch, state);
}

GEMMSTONE_NAMESPACE_END
