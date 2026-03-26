from bleak import BleakScanner
import asyncio

async def scan_once(timeout=5.0):
    print(f"Scanning for Muse devices (timeout: {timeout} seconds)...")
    devices = await BleakScanner.discover(timeout=timeout)
    muse_devices = []
    for d in devices:
        if d.name and "Muse" in d.name:
            print(f"Found Muse device - Name: {d.name}, Address: {d.address}")
            print(f"    Details: {d}")
            muse_devices.append(d)
    
    if not muse_devices:
        print("No Muse devices found nearby")
    return muse_devices

async def scan_continuous():
    print("Continuously scanning for Muse devices... Press Ctrl+C to stop")
    while True:
        await scan_once()
        # Wait 5 seconds before next scan
        await asyncio.sleep(5)

if __name__ == "__main__":
    # Use scan_once() for a single scan
    asyncio.run(scan_once())
    
    # Use scan_continuous() for continuous scanning
    #asyncio.run(scan_continuous())
