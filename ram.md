 The intuitive thought is: "If the file is on the SSD, why doesn't the SSD just copy it straight into Python's memory buffer in RAM? Why involve the OS kernel at all?"

  The reason it cannot do that comes down to two fundamental hardware rules of all modern computers.

  ---

  Hardware Rule 1: The SSD Controller Only Speaks "Physical RAM", but Python Only Knows "Virtual RAM"

  When your computer reads from an SSD, the CPU does not copy the bytes byte-by-byte. That would be way too slow.

  Instead, the SSD has a hardware chip called a DMA Controller (Direct Memory Access). The CPU gives the SSD an order: "Push this file directly over the PCIe bus straight into the physical RAM chips."

   1 [ SSD Controller (DMA) ]
   2            │
   3            │ Hardware PCIe Bus
   4            ▼
   5 [ Physical RAM Chips (Silicon Pins) ]

  Here is the problem:
   - The SSD DMA engine only understands PHYSICAL memory addresses (e.g., "Put this data on RAM chip #1, row 4,096").
   - Python is NEVER allowed to know physical memory addresses! 

  For security and memory protection, Python lives in an illusion called Virtual Memory. The CPU’s hardware Memory Management Unit (MMU) translates Python’s fake virtual addresses into real physical RAM addresses behind the scenes.

  Because Python does not know where the real physical silicon chips are, the SSD hardware controller cannot deposit data into Python's private memory space. Only the operating system kernel holds the master map of physical RAM.

  Therefore, the SSD DMA engine deposits the data into physical memory pages allocated and owned by the OS Kernel.

  ---

  Hardware Rule 2: SSDs Can Only Read in 4,096-Byte "Pages", Not Arbitrary Bytes

  SSDs cannot read 50 bytes or 120 bytes. At the silicon level, flash memory can only be read in fixed hardware blocks called Pages (almost universally 4,096 bytes / 4 KB).

  Furthermore, the SSD's DMA hardware requires that the destination memory address in RAM be strictly aligned to a 4,096-byte boundary (e.g., address 0x1000, 0x2000, 0x3000).

  Now look at what Python does when you run:

   1 data = f.read(100) # Python wants 100 bytes
   - Python's memory allocator puts the variable data somewhere on its private heap—for example, at unaligned byte address 0x7fff8421a10c.
   - If the SSD DMA controller tried to write 4,096 bytes directly to that unaligned address, it would overwrite and destroy all the variables sitting next to it in Python's memory!

  How the OS Solves This:
   1. The SSD DMA hardware writes the clean 4,096-byte page into a perfectly aligned page in Kernel RAM (the Page Cache).
   2. The CPU then copies just the 100 bytes Python asked for into Python’s variable address:

   1 [ SSD Disk ]
   2      │
   3      │ 1. DMA dumps full 4,096-byte hardware page
   4      ▼
   5 [ OS Kernel Page Cache (RAM) ]
   6      │
   7      │ 2. CPU extracts exact bytes Python asked for
   8      ▼
   9 [ Python's Variable Address (RAM) ]

  ---

  Can an SSD Ever Bypass the OS Cache? (Direct I/O)

  Yes, but it has strict requirements.

  In Linux and Windows, there is an advanced flag called Direct I/O (O_DIRECT in Linux, FILE_FLAG_NO_BUFFERING in Windows). High-end databases like Oracle or RocksDB use it.

  To use Direct I/O:
   1. You must allocate memory that is strictly page-aligned (multiples of 4,096 bytes).
   2. Every read request must be an exact multiple of 4,096 bytes (you cannot read 100 bytes).
   3. The OS Page Cache is completely disabled. If you read the exact same data 2 seconds later, your computer has to re-read the slow SSD all over again!

  Standard Python open().read() and numpy.load() do not use Direct I/O because general-purpose software relies on the OS cache to avoid re-reading disks.

  ---

  And Here is the Beauty of mmap in DriveSearch!

  Now you can see why mmap is so clever:

  When DriveSearch runs:

   1 vectors = np.load(shard_path, mmap_mode="r")

  If the file is not yet in RAM:
   1. DriveSearch tells the OS: "Map this file into my memory space."
   2. When the math code (block @ query.T) first touches row 0, the CPU hardware raises a Page Fault ("This page is still on the SSD!").
   3. The OS pauses Python for a millisecond, and the SSD DMA controller pushes the 4KB block into physical RAM (Page Cache).
   4. Here is the zero-copy magic: The OS updates the CPU's MMU page tables so that Python's virtual pointer points directly to that exact same page!

  There is no second copy. The SSD wrote the data to physical RAM once via DMA, and Python computes directly on that exact same physical RAM chip address!
