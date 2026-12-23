import struct, zlib
from pathlib import Path
n=64
raw=bytearray()
for y in range(n):
    raw.append(0)
    for x in range(n):
        # teal rounded tile with a white CPU die and small coral priority bars
        dx,dy=x-31.5,y-31.5
        bg=(36,161,137,255)
        if abs(dx)<19 and abs(dy)<19:
            bg=(247,250,252,255)
        if (abs(dx)<12 and abs(dy)<12) or (abs(dx)<17 and abs(dy)<17 and (abs(dx)>13 or abs(dy)>13)):
            bg=(48,73,91,255)
        if 26<=x<=37 and 25<=y<=38:
            bg=(90,196,177,255)
        if 28<=x<=35 and 21<=y<=24 or 28<=x<=35 and 39<=y<=42 or 21<=x<=24 and 28<=y<=35 or 39<=x<=42 and 28<=y<=35:
            bg=(48,73,91,255)
        if 45<=x<=56 and 12<=y<=16 or 49<=x<=56 and 20<=y<=24 or 43<=x<=56 and 28<=y<=32:
            bg=(255,111,117,255)
        raw.extend(bg)
def chunk(tag,data): return struct.pack('>I',len(data))+tag+data+struct.pack('>I',zlib.crc32(tag+data)&0xffffffff)
png=b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>2I5B',n,n,8,6,0,0,0))+chunk(b'IDAT',zlib.compress(bytes(raw),9))+chunk(b'IEND',b'')
ico=struct.pack('<HHH',0,1,1)+struct.pack('<BBBBHHII',n,n,0,0,1,32,len(png),22)+png
Path(__file__).with_name('fuzzy_cpu_scheduler.ico').write_bytes(ico)
