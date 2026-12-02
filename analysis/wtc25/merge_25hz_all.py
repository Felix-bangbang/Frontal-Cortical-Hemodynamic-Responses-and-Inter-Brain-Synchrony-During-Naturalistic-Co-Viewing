#!/usr/bin/env python3
"""Merge complete 25-Hz chunks and refuse to export incomplete channel matrices."""
import argparse
from compute_25hz_chunks import merge
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('--film',choices=['Audio','Comedy','Horror'],required=True)
 p.add_argument('--marker',choices=['hbo','hbr'],required=True)
 p.add_argument('--analysis',choices=['raw92','clean88'],required=True)
 p.add_argument('--channel',type=int,required=True)
 p.add_argument('--step',type=int,default=8)
 a=p.parse_args()
 print(merge(a.film,a.marker,a.analysis,a.channel,a.step))
