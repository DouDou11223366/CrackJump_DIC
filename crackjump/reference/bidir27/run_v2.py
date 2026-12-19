"""Numerical kernel for reference-coordinate discontinuous DIC."""

from confirm_component import BETA, D, augment_tracks, curve, global_search, importlib, oldmake, reverse, setup, states, weight
from sampling_v2 import cv2, encode_old, np, time

def make(a,bs,tr,c,w,tip,kind,block,real=False,style='env'):
 m=D.make(a,bs,tr,c,w,tip,kind,block,style,c,.30) if not real else oldmake(a,bs,tr,c,w,tip,kind,block,style,c,.30)
 # actual fit/val/test positions identical within all branches, real historical grid retained.
 return m
