use std::collections::HashMap;

use sha2::{Digest, Sha256};

use super::*;
use crate::{boot::DramSize, memory::GuestRam, soc::mc::Mc};

const ROOT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../");
const PACKAGE1: &str =
    "fw_dump/0100000000000819/da6ae627428f5fe36e26aafa833515a8/section0_romfs/nx/package1";
const IRAM: u32 = 0x4000_0000;
const IRAM_SIZE: usize = 0x4_0000;
const DRAM: u64 = 0x8000_0000;
/// Where package1ldr points the TSEC's code DMA, and how much it loads.
const FIRMWARE_AT: u32 = 0x4001_0E00;
const FIRMWARE_SIZE: u32 = 0x3300;
/// Host1x syncpoint 160, where package1ldr leaves the magic Keygen checks.
const HOST1X_MAGIC_AT: u32 = 0x5000_3300;
const HOST1X_MAGIC: u32 = 0x34C2_E1DA;
/// SOR1's HDCP registers, in the order Keygen writes `tsec_key` to them.
const SOR1_HDCP: [u32; 4] = [0x5458_01E8, 0x5458_021C, 0x5458_0208, 0x5458_020C];
/// What package1's firmware leaves in `MAILBOX1` once Keygen succeeded.
const KEYGEN_SUCCESS: u32 = 0xB0B0_B0B0;

/// IRAM, host1x's magic and SOR1's HDCP registers, which keep every write;
/// nothing answers anywhere else.
#[derive(Default)]
struct Soc {
    iram: Mutex<Vec<u8>>,
    registers: Mutex<HashMap<u32, u32>>,
    written: Mutex<Vec<(u32, u32)>>,
}

impl Soc {
    fn new() -> Arc<Self> {
        let soc = Self::default();
        *soc.iram.lock().unwrap() = vec![0; IRAM_SIZE];
        soc.registers.lock().unwrap().extend(
            [(HOST1X_MAGIC_AT, HOST1X_MAGIC)]
                .into_iter()
                .chain(SOR1_HDCP.map(|at| (at, 0))),
        );
        Arc::new(soc)
    }

    fn iram_span(address: u32, len: usize) -> Option<std::ops::Range<usize>> {
        let at = address.checked_sub(IRAM)? as usize;
        (at + len <= IRAM_SIZE).then_some(at..at + len)
    }
}

impl TsecSoc for Soc {
    fn ahb_read(&self, address: u32, buffer: &mut [u8]) -> Result<(), AhbFault> {
        if let Some(span) = Self::iram_span(address, buffer.len()) {
            buffer.copy_from_slice(&self.iram.lock().unwrap()[span]);
            return Ok(());
        }
        let value = *self
            .registers
            .lock()
            .unwrap()
            .get(&address)
            .ok_or(AhbFault::NoDevice)?;
        buffer.copy_from_slice(&value.to_le_bytes());
        Ok(())
    }

    fn ahb_write(&self, address: u32, data: &[u8]) -> Result<(), AhbFault> {
        if let Some(span) = Self::iram_span(address, data.len()) {
            self.iram.lock().unwrap()[span].copy_from_slice(data);
            return Ok(());
        }
        let mut registers = self.registers.lock().unwrap();
        let register = registers.get_mut(&address).ok_or(AhbFault::NoDevice)?;
        *register = u32::from_le_bytes(data.try_into().unwrap());
        self.written.lock().unwrap().push((address, *register));
        Ok(())
    }
}

struct Bench {
    tsec: Tsec,
    mc: Arc<Mc>,
    ram: Arc<GuestRam>,
    soc: Arc<Soc>,
    notes: Arc<Notes>,
}

impl Bench {
    /// The memory controller with package1ldr's IRAM aperture open.
    fn new(keys: &KeySet) -> Self {
        let mc = Arc::new(Mc::new(DramSize::Gb4));
        mc.write(0, MC_IRAM_BOM, 4, 0x4000_0000).unwrap();
        mc.write(0, MC_IRAM_TOM, 4, 0x8000_0000).unwrap();
        let ram = Arc::new(GuestRam::new(DRAM, 0x4000).unwrap());
        let notes: Arc<Notes> = Arc::default();
        let tsec = Tsec::new(
            DeviceMemory::new(&mc, &ram, SMMU_TSEC_ASID),
            Arc::clone(&notes),
            7,
        );
        let soc = Soc::new();
        tsec.connect(Arc::clone(&soc) as Arc<dyn TsecSoc>, keys);
        Self {
            tsec,
            mc,
            ram,
            soc,
            notes,
        }
    }

    fn read(&self, offset: u64) -> Option<u32> {
        self.tsec.read(0, offset, 4).map(|value| value as u32)
    }

    fn write(&self, offset: u64, value: u32) -> Option<()> {
        self.tsec.write(0, offset, 4, value.into())
    }

    /// What package1ldr does from its DMA setup to the start
    /// (`tsec_boot`, text 0xBB4); returns the `CPUCTL` write's outcome.
    fn boot_like_package1ldr(&self) -> Option<()> {
        self.write(DMACTL, 0).unwrap();
        self.write(IRQMSET, 0xFFF2).unwrap();
        self.write(IRQDEST, 0xFFF0).unwrap();
        self.write(ITFEN, 3).unwrap();
        self.write(DMATRFBASE, FIRMWARE_AT >> 8).unwrap();
        for offset in (0..FIRMWARE_SIZE).step_by(IMEM_BLOCK) {
            self.write(DMATRFMOFFS, offset).unwrap();
            self.write(DMATRFFBOFFS, offset).unwrap();
            self.write(DMATRFCMD, DMATRFCMD_IMEM).unwrap();
        }
        self.write(MAILBOX1, 0).unwrap();
        self.write(MAILBOX0, 1).unwrap();
        self.write(BOOTVEC, 0).unwrap();
        self.write(CPUCTL, CPUCTL_STARTCPU)
    }
}

fn sha256(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}

#[test]
fn host_interface_registers_behave_as_documented() {
    let bench = Bench::new(&KeySet::default());
    bench.write(IRQSSET, 0x11).unwrap();
    bench.write(IRQSCLR, 0x01).unwrap();
    assert_eq!(bench.read(IRQSTAT), Some(0x10));
    bench.write(IRQMSET, 0xFFF2).unwrap();
    bench.write(IRQMCLR, 0x2).unwrap();
    assert_eq!(bench.read(IRQMASK), Some(0xFFF0));
    bench.write(MAILBOX1, 0xDEAD_BEEF).unwrap();
    assert_eq!(bench.read(MAILBOX1), Some(0xDEAD_BEEF));
    bench.write(DMACTL, 0x6).unwrap();
    assert_eq!(bench.read(DMACTL), Some(0));
    assert_eq!(bench.read(IDLESTATE), Some(0));
    assert_eq!(bench.read(CPUCTL), Some(0));
    assert_eq!(bench.read(DMATRFCMD), Some(DMATRFCMD_IDLE));
    // 32 KiB of code, 16 KiB of data; core revision 5.
    assert_eq!(bench.read(HWCFG), Some(0x80 | 0x40 << 9));
    assert_eq!(bench.read(HWCFG1), Some(5));
    // Programmed I/O with auto-increment, both memories.
    bench.write(IMEMC, PORT_AINCW | 0x100).unwrap();
    bench.write(IMEMT, 1).unwrap();
    bench.write(IMEMD, 0x1122_3344).unwrap();
    bench.write(IMEMD, 0x5566_7788).unwrap();
    assert_eq!(bench.read(IMEMC), Some(PORT_AINCW | 0x108));
    bench.write(IMEMC, PORT_AINCR | 0x104).unwrap();
    assert_eq!(bench.read(IMEMD), Some(0x5566_7788));
    bench.write(DMEMC, PORT_AINCW).unwrap();
    bench.write(DMEMD, 7).unwrap();
    bench.write(DMEMC, 0).unwrap();
    assert_eq!(bench.read(DMEMD), Some(7));
    // A secret page reads back as the secret marker once complete.
    bench
        .write(IMEMC, PORT_AINCW | PORT_SECRET | 0x200)
        .unwrap();
    for word in 0..0x40 {
        bench.write(IMEMD, word).unwrap();
    }
    bench.write(IMEMC, 0x200).unwrap();
    assert_eq!(bench.read(IMEMD), Some(SECRET_WORD));
    // The KFUSE key loads at once; the generator is ready once enabled.
    bench.write(SCP_CTL_PKEY, SCP_PKEY_REQUEST).unwrap();
    assert_eq!(
        bench.read(SCP_CTL_PKEY),
        Some(SCP_PKEY_REQUEST | SCP_PKEY_LOADED)
    );
    assert_eq!(bench.read(SCP_RNG_STAT0), Some(0));
    bench.write(SCP_CTL1, SCP_CTL1_RNG_ENABLE).unwrap();
    assert_eq!(bench.read(SCP_RNG_STAT0), Some(1));
    assert!(bench.notes.take().is_empty());
    // Unknown registers, widths and CPUCTL values are refused.
    assert_eq!(bench.read(0x0000), None);
    assert_eq!(bench.tsec.read(0, MAILBOX0, 1), None);
    assert_eq!(bench.write(CPUCTL, 3), None);
    assert!(
        bench
            .notes
            .take()
            .iter()
            .all(|note| note.starts_with("TSEC: "))
    );
}

#[test]
fn bar0_reaches_the_host1x_side_and_reports_what_does_not_answer() {
    let bench = Bench::new(&KeySet::default());
    bench.write(BAR0_ADDR, HOST1X_MAGIC_AT).unwrap();
    bench.write(BAR0_CTL, 0x8000_00F1).unwrap();
    assert_eq!(bench.read(BAR0_DATA), Some(HOST1X_MAGIC));
    assert_eq!(bench.read(BAR0_CTL).unwrap() & BAR0_STATUS, 0);
    bench.write(BAR0_ADDR, SOR1_HDCP[0]).unwrap();
    bench.write(BAR0_DATA, 0x1234).unwrap();
    bench.write(BAR0_CTL, 0x8000_00F2).unwrap();
    assert_eq!(*bench.soc.written.lock().unwrap(), [(SOR1_HDCP[0], 0x1234)]);
    bench.write(BAR0_ADDR, 0x5000_0000).unwrap();
    bench.write(BAR0_CTL, 0x8000_00F1).unwrap();
    assert_eq!(
        bench.read(BAR0_CTL).unwrap() & BAR0_STATUS,
        BAR0_STATUS_ERROR
    );
    assert_eq!(bench.write(BAR0_CTL, 0x8000_0011), None);
}

#[test]
fn dma_moves_blocks_through_the_memory_controller() {
    let bench = Bench::new(&KeySet::default());
    // Code from IRAM through the aperture: one 256-byte block.
    let pattern: Vec<u8> = (0..=255).collect();
    bench.soc.ahb_write(FIRMWARE_AT, &pattern).unwrap();
    bench.write(DMATRFBASE, FIRMWARE_AT >> 8).unwrap();
    bench.write(DMATRFMOFFS, 0x200).unwrap();
    bench.write(DMATRFFBOFFS, 0).unwrap();
    bench.write(DMATRFCMD, DMATRFCMD_IMEM).unwrap();
    bench.write(IMEMC, PORT_AINCR | 0x2FC).unwrap();
    assert_eq!(bench.read(IMEMD), Some(0xFFFE_FDFC));
    // Data from DRAM, 16 bytes (size field 2), and back out.
    bench.ram.write(DRAM + 0x40, &[0xA5; 16]).unwrap();
    bench.write(DMATRFBASE, (DRAM >> 8) as u32).unwrap();
    bench.write(DMATRFMOFFS, 0x10).unwrap();
    bench.write(DMATRFFBOFFS, 0x40).unwrap();
    bench.write(DMATRFCMD, 2 << 8).unwrap();
    bench.write(DMEMC, 0x1C).unwrap();
    assert_eq!(bench.read(DMEMD), Some(0xA5A5_A5A5));
    bench.write(DMATRFFBOFFS, 0x80).unwrap();
    bench.write(DMATRFCMD, DMATRFCMD_WRITE | 2 << 8).unwrap();
    let mut out = [0; 16];
    bench.ram.read(DRAM + 0x80, &mut out).unwrap();
    assert_eq!(out, [0xA5; 16]);
    // Where nothing answers, reads are all ones and writes vanish: below
    // the aperture, and in it where no device is.
    for base in [0x10, 0x5000_0000 >> 8] {
        bench.write(DMATRFBASE, base).unwrap();
        bench.write(DMATRFFBOFFS, 0).unwrap();
        bench.write(DMATRFCMD, 2 << 8).unwrap();
        assert_eq!(bench.read(DMEMD), Some(0xFFFF_FFFF));
        bench.write(DMATRFCMD, DMATRFCMD_WRITE | 2 << 8).unwrap();
    }
    assert!(bench.soc.written.lock().unwrap().is_empty());
    assert!(bench.notes.take().is_empty());
    // Through an enabled SMMU, unaligned, secure or context DMA: refused.
    bench.write(DMATRFBASE, FIRMWARE_AT >> 8).unwrap();
    bench.write(DMATRFMOFFS, 0x80).unwrap();
    assert_eq!(bench.write(DMATRFCMD, DMATRFCMD_IMEM), None);
    bench.write(DMATRFMOFFS, 0).unwrap();
    assert_eq!(bench.write(DMATRFCMD, DMATRFCMD_IMEM | 1 << 2), None);
    assert_eq!(bench.write(DMATRFCMD, DMATRFCMD_IMEM | 1 << 12), None);
    bench.mc.write(0, SMMU_TSEC_ASID, 4, 0x8000_0001).unwrap();
    assert_eq!(bench.write(DMATRFCMD, DMATRFCMD_IMEM), None);
    bench.write(TFBIF_TRANSCFG, 1).unwrap();
    assert_eq!(bench.write(DMATRFCMD, DMATRFCMD_IMEM), Some(()));
}

/// A firmware of no particular kind runs: it answers in a mailbox, waits
/// there for the host, and stops when told.
#[test]
fn another_firmware_runs_on_the_processor() {
    let bench = Bench::new(&KeySet::default());
    let program = [
        0x49, 0x00, 0x11, // mov $r9 0x1100 (MAILBOX1)
        0xCF, 0x98, 0x00, // iord $r8 I[$r9]
        0x90, 0x88, 0x01, // add b32 $r8 $r8 1
        0xF6, 0x98, 0x00, // iowr I[$r9] $r8
        0x49, 0x00, 0x10, // mov $r9 0x1000 (MAILBOX0)
        0xCF, 0x98, 0x00, // iord $r8 I[$r9]
        0xB0, 0x86, 0x55, // cmp b32 $r8 0x55
        0xF4, 0x1B, 0xFA, // bra ne -6
        0xF8, 0x02, // exit
    ];
    let mut page = [0u8; IMEM_BLOCK];
    page[..program.len()].copy_from_slice(&program);
    // The page is uploaded at physical 0x200 and mapped at virtual 0.
    bench.write(IMEMC, PORT_AINCW | 0x200).unwrap();
    bench.write(IMEMT, 0).unwrap();
    for word in page.as_chunks::<4>().0 {
        bench.write(IMEMD, u32::from_le_bytes(*word)).unwrap();
    }
    bench.write(MAILBOX1, 0x10).unwrap();
    bench.write(BOOTVEC, 0).unwrap();
    bench.write(CPUCTL, CPUCTL_STARTCPU).unwrap();
    assert_eq!(bench.read(MAILBOX1), Some(0x11));
    assert_eq!(bench.read(CPUCTL), Some(0), "it waits for the host");
    assert_eq!(bench.read(IDLESTATE), Some(1));
    assert_eq!(bench.write(CPUCTL, CPUCTL_STARTCPU), None, "it is running");
    bench.write(MAILBOX0, 0x55).unwrap();
    assert_eq!(bench.read(CPUCTL), Some(CPUCTL_HALTED));
    assert_eq!(bench.read(IRQSTAT).unwrap() & IRQ_HALT, IRQ_HALT);
    // Started again, it runs again from the boot vector.
    bench.write(CPUCTL, CPUCTL_STARTCPU).unwrap();
    assert_eq!(bench.read(MAILBOX1), Some(0x12));
    assert_eq!(bench.read(CPUCTL), Some(CPUCTL_HALTED));
}

fn package1() -> Vec<u8> {
    std::fs::read(format!("{ROOT}{PACKAGE1}")).expect("required package1 extraction in fw_dump")
}

/// package1's TSEC firmware of 23.5.0 run for real with the key file's
/// secrets: the boot ROM authenticates KeygenLdr, Keygen and SecureBoot,
/// KeygenLdr checks Boot's MAC and decrypts Keygen, and Keygen derives the
/// console's `tsec_key` into SOR1 and reports success. With nothing else
/// of the SoC there, SecureBoot's first check of it fails and the
/// firmware stops in its failure epilogue, cleanly.
#[test]
fn the_23_5_0_firmware_derives_the_tsec_key_into_sor1() {
    let keys = KeySet::load(std::path::Path::new(&format!("{ROOT}prod_newer.keys")))
        .expect("required key file");
    let bench = Bench::new(&keys);
    bench.soc.ahb_write(0x4001_0000, &package1()).unwrap();
    assert_eq!(
        bench.boot_like_package1ldr(),
        Some(()),
        "{:?}",
        bench.notes.take()
    );
    assert!(bench.notes.take().is_empty());
    assert_eq!(bench.read(CPUCTL), Some(CPUCTL_HALTED));
    assert_eq!(bench.read(MAILBOX1), Some(KEYGEN_SUCCESS));
    let written = bench.soc.written.lock().unwrap();
    let key: Vec<u8> = written[..4]
        .iter()
        .zip(SOR1_HDCP)
        .flat_map(|(&(address, value), expected)| {
            assert_eq!(address, expected);
            value.to_le_bytes()
        })
        .collect();
    assert_eq!(sha256(&key), sha256(keys.tsec_key().unwrap()));
    drop(written);
    // The data memory is left filled with SecureBoot's pattern.
    bench.write(DMEMC, 0x100).unwrap();
    assert_eq!(bench.read(DMEMD), Some(0x331));
    // The state survives a snapshot.
    let saved = bench.tsec.save().unwrap();
    let other = Bench::new(&keys);
    other.tsec.restore(&saved).unwrap();
    assert_eq!(other.read(CPUCTL), Some(CPUCTL_HALTED));
    assert_eq!(other.read(MAILBOX1), Some(KEYGEN_SUCCESS));
}

/// Without the TSEC's secrets the boot ROM cannot check the first secret
/// page, and the start is refused, naming the missing secret.
#[test]
fn the_firmware_without_the_secrets_is_refused() {
    let bench = Bench::new(&KeySet::default());
    bench.soc.ahb_write(0x4001_0000, &package1()).unwrap();
    assert_eq!(bench.boot_like_package1ldr(), None);
    let notes = bench.notes.take();
    assert!(
        notes.iter().any(|note| note.contains("tsec_secret_")),
        "{notes:?}"
    );
}
