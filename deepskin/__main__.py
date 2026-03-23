#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import cv2
import argparse

from .__version__ import __version__
from .segmentation import wound_segmentation
from .segmentation import softmax_to_labels
from .constants import GREEN_COLOR_CODE
from .constants import RED_COLOR_CODE
from .constants import RESET_COLOR_CODE
from .pwat import evaluate_PWAT_score
from .segmentation_report import generate_segmentation_report
from .segmentation_report import save_report

__author__  = ['Nico Curti']
__email__ = ['nico.curti2@unibo.it']

def parse_args ():

  description = ('deepskin library - '
    'Wound analysis using smartphone images'
  )

  parser = argparse.ArgumentParser(
    prog='deepskin',
    argument_default=None,
    add_help=True,
    prefix_chars='-',
    allow_abbrev=True,
    description=description,
    epilog=f'Deepskin Python package v{__version__}'
  )

  parser.add_argument(
    '--version', '-v',
    dest='version',
    required=False,
    action='store_true',
    default=False,
    help='Get the current version installed',
  )

  parser.add_argument(
    '--input', '-i',
    dest='filepath',
    required=False,
    action='store',
    default=None,
    type=str,
    help=(
      'Input filename or path on which load the image. '
      'Ref https://docs.opencv.org/4.x/d4/da8/group__imgcodecs.html '
      'for the list of supported formats. '
    )
  )

  parser.add_argument(
    '--verbose', '-w',
    dest='verbose',
    required=False,
    action='store_true',
    default=True,
    help='Enable/Disable the code logging',
  )

  parser.add_argument(
    '--mask', '-m',
    dest='mask',
    required=False,
    action='store_true',
    default=False,
    help=(
      'Evaluate the semantic segmentation mask using the Deepskin model; '
      'the resulting mask will be saved to a png file in the same location '
      'of the input file'
    )
  )

  parser.add_argument(
    '--pwat', '-p',
    dest='pwat',
    required=False,
    action='store_true',
    default=False,
    help='Compute the PWAT score of the given wound-image',
  )

  parser.add_argument(
    '--mask-format',
    dest='mask_format',
    required=False,
    action='store',
    default='rgb',
    type=str,
    choices=['labels', 'rgb', 'onehot'],
    help=(
      'Output format for the segmentation mask. '
      'Options: labels (2D integer label map), rgb (RGB visualization), '
      'onehot (3-channel one-hot encoded). Default: rgb'
    )
  )

  parser.add_argument(
    '--report',
    dest='report_path',
    required=False,
    action='store',
    default=None,
    type=str,
    help=(
      'Path to save the JSON segmentation report. '
      'If not specified, no report is generated.'
    )
  )

  args = parser.parse_args()

  return args

def main ():

  args = parse_args()

  if args.verbose:
    print(fr'''{GREEN_COLOR_CODE}
     _                     _    _
    | |                   | |  (_)
  __| | ___  ___ _ __  ___| | ___ _ __
 / _` |/ _ \/ _ \ '_ \/ __| |/ / | '_ \
| (_| |  __/  __/ |_) \__ \   <| | | | |
 \__,_|\___|\___| .__/|___/_|\_\_|_| |_|
                | |
                |_|
      {RESET_COLOR_CODE}''',
      end='\n',
      flush=True,
    )

  if args.version:
    print(f'Deepskin package v{__version__}',
      end='\n', flush=True
    )
    exit(0)

  if args.filepath is None:
    print(
      f'{RED_COLOR_CODE}deepskin Error: the following arguments are required: --input/-i{RESET_COLOR_CODE}',
      end='\n',
      flush=True,
    )
    exit(1)
  elif not os.path.exists(args.filepath):
    print((
      f'{RED_COLOR_CODE}deepskin Error:{RESET_COLOR_CODE} input image file not found\n'
      f'Given: {args.filepath}'
      ),
      end='\n',
      flush=True,
    )
    exit(1)

  if args.verbose:
    print(f'Load the input image...',
      end='',
      flush=True,
    )

  bgr = cv2.imread(args.filepath, cv2.IMREAD_COLOR)
  rgb = bgr[..., ::-1]

  if args.verbose:
    print(f' {GREEN_COLOR_CODE}[DONE]{RESET_COLOR_CODE}',
      end='\n',
      flush=True
    )

  need_softmax = args.report_path is not None
  need_segmentation = args.mask or args.pwat or args.report_path

  if need_segmentation:
    result = wound_segmentation(
      img=rgb,
      tol=0.5,
      verbose=args.verbose,
      output_format=args.mask_format,
      return_softmax=need_softmax
    )

    if need_softmax:
      mask, softmax_probs = result
    else:
      mask = result
      softmax_probs = None

    if args.mask:
      outdir = os.path.dirname(args.filepath)
      if not outdir:
        outdir = '.'
      name = os.path.basename(args.filepath)
      name, _ = os.path.splitext(name)

      if args.mask_format == 'labels':
        ext = '.png'
        outfile = os.path.join(outdir, f'{name}_deepskin_labels{ext}')
        cv2.imwrite(outfile, mask)
      elif args.mask_format == 'onehot':
        ext = '.png'
        outfile = os.path.join(outdir, f'{name}_deepskin_onehot{ext}')
        cv2.imwrite(outfile, mask[..., ::-1])
      else:
        ext = '.png'
        outfile = os.path.join(outdir, f'{name}_deepskin_mask{ext}')
        cv2.imwrite(outfile, mask[..., ::-1])

      if args.verbose:
        print(f'{GREEN_COLOR_CODE}Mask saved to: {outfile}{RESET_COLOR_CODE}',
          end='\n',
          flush=True
        )

    if args.report_path:
      if args.mask_format == 'labels':
        labels = mask
      elif softmax_probs is not None:
        labels = softmax_to_labels(softmax_probs)
      else:
        raise ValueError("Cannot generate report: softmax probabilities not available and mask_format is not 'labels'")

      report = generate_segmentation_report(
        labels=labels,
        softmax_probs=softmax_probs,
        image_size=(rgb.shape[1], rgb.shape[0])
      )

      save_report(report, args.report_path)

      if args.verbose:
        print(f'{GREEN_COLOR_CODE}Report saved to: {args.report_path}{RESET_COLOR_CODE}',
          end='\n',
          flush=True
        )

    if args.pwat:
      if args.mask_format == 'rgb':
        mask_for_pwat = mask
      elif args.mask_format == 'onehot':
        mask_for_pwat = mask[..., ::-1]
      else:
        from .segmentation import labels_to_rgb
        mask_for_pwat = labels_to_rgb(mask)

      pwat = evaluate_PWAT_score(
        img=rgb,
        mask=mask_for_pwat,
        verbose=args.verbose,
      )

      print(f'{GREEN_COLOR_CODE}PWAT prediction: {pwat:.3f}{RESET_COLOR_CODE}',
        end='\n',
        flush=True,
      )


if __name__ == '__main__':

  main ()
