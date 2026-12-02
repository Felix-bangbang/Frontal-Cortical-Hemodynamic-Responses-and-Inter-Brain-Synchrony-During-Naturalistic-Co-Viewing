#!/usr/bin/env python3
"""Run one isolated 25 Hz A-row chunk. Fresh Python process per chunk avoids resource exhaustion."""
import argparse
from compute_25hz_chunks import task
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('--film',choices=['Audio','Comedy','Horror'],required=True)
 p.add_argument('--marker',choices=['hbo','hbr'],required=True)
 p.add_argument('--analysis',choices=['raw92','clean88'],required=True)
 p.add_argument('--channel',type=int,required=True)
 p.add_argument('--row-start',type=int,required=True)
 p.add_argument('--row-stop',type=int,required=True)
 a=p.parse_args()
 assert 0<=a.channel<24
 assert 0<=a.row_start<a.row_stop<=(46 if a.analysis=='raw92' else 44)
 print(task(a.film,a.marker,a.analysis,a.channel,a.row_start,a.row_stop))
