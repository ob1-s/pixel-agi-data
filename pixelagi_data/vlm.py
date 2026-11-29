"""Pixel-native multimodal SFT adapter, without duplicate PNG storage.

The primary objective is reference-guided copying: given a legitimate human-art
reference crop and a damaged canvas crop, emit one exact local palette patch.
This measures vision-to-action grounding, *not* independent artistic invention.
Keep unguided restoration as a separate ambiguous-completion benchmark.
"""
from __future__ import annotations

import json
from pathlib import Path
from PIL import Image
from .core import normalize_transparency
from .sft import render_input


def _context_box(image: Image.Image, bbox, margin: int):
    if margin < 0:
        raise ValueError('margin must be nonnegative')
    x0,y0,x1,y1 = map(int, bbox)
    if not (0 <= x0 < x1 <= image.width and 0 <= y0 < y1 <= image.height):
        raise ValueError('Target patch is outside source')
    return (max(0,x0-margin),max(0,y0-margin),
            min(image.width,x1+margin),min(image.height,y1+margin))


def _composite_checker(image: Image.Image, cell=4) -> Image.Image:
    """Expose alpha to RGB-only VLM processors on a quiet pixel checkerboard."""
    image=normalize_transparency(image)
    back=Image.new('RGBA', image.size, '#e4e9f0ff')
    pix=back.load()
    for y in range(image.height):
        for x in range(image.width):
            if (x//cell+y//cell)%2:
                pix[x,y]=(193,201,214,255)
    back.alpha_composite(image)
    return back.convert('RGB')


def _nearest_zoom(image: Image.Image, min_side=256, max_zoom=8):
    if min_side < 1 or max_zoom < 1:
        raise ValueError('positive image zoom required')
    f=max(1,min(max_zoom, (min_side+min(image.size)-1)//min(image.size)))
    return image.resize((image.width*f,image.height*f), Image.Resampling.NEAREST)


def model_input(root: Path, record: dict, *, objective='reference_copy', margin=12,
                min_crop_side=256, max_zoom=8):
    """Return text plus 1 or 2 PIL images, NEVER target tile bytes in user prompt.

    Image A is the reference crop in reference_copy. Image B is the same region
    with damage applied. Both are zoomed NEAREST preserving pixel-grid geometry.
    For unguided_restore, only the damaged crop is supplied: exact identity may
    be unknowable; compare against a no-op baseline, not just exact target.
    """
    if objective not in ('reference_copy','unguided_restore'):
        raise ValueError('Unknown VLM objective')
    root=Path(root)
    source=normalize_transparency(Image.open(root / record['source_image']))
    crop=_context_box(source, record['bbox'], margin)
    damaged=render_input(root,record)
    ref=_nearest_zoom(_composite_checker(source.crop(crop)),min_crop_side,max_zoom)
    observed=_nearest_zoom(_composite_checker(damaged.crop(crop)),min_crop_side,max_zoom)
    x0,y0,x1,y1=map(int,record['bbox'])
    common=(f'Canvas {source.width}x{source.height}. Target patch ({x0},{y0}) '
            f'to ({x1},{y1}), width {x1-x0}, height {y1-y0}. '
            f'Images show nearest-neighbor zoomed crop ({crop[0]},{crop[1]}) '
            f'to ({crop[2]},{crop[3]}); one logical pixel may appear as multiple screen pixels. '
            'Return exactly one JSON tile action with global x,y, colors, symbol_width, rows. '
            'Preserve all pixels outside the target patch. Do not draw SVG or use image compression.')
    if objective=='reference_copy':
        msg='Image 1 is the clean pixel-art reference. Image 2 is the damaged canvas. '+common
        images=[ref,observed]
    else:
        msg='The image shows damaged pixel art. Infer a plausible repair. '+common
        images=[observed]
    return {'text':msg,'images':images,'objective':objective,'crop':crop,
            'bbox':tuple(record['bbox'])}


def chat_sft_example(root: Path, record: dict, *, objective='reference_copy'):
    """TRL-friendly conversational record with PIL image messages.

    The clean source is intentionally visible as image input only for
    reference_copy. Targets are kept in the assistant turn, not duplicated as
    grid strings in a user turn. This is an *in-memory* example.
    """
    d=model_input(root,record,objective=objective)
    # TRL vision dataset convention: image placeholders in `messages`, with
    # actual PIL pixels in a parallel top-level `images` list. Do not embed PIL
    # objects inside `messages[*].content`.
    content=[{'type':'text','text':d['text']}]
    content.extend({'type':'image'} for _ in d['images'])
    return {'messages':[
        {'role':'user','content':content},
        {'role':'assistant','content':[{'type':'text','text':json.dumps(record['assistant'],separators=(',',':'))}]}
    ], 'images':d['images'], 'task_id':record['id'], 'objective':objective}


def sample_visual(root:Path, record:dict, out:Path, *,objective='reference_copy'):
    """Create a disposable debug preview; not a dataset exporter."""
    v=model_input(root,record,objective=objective)
    ims=v['images']
    h=max(im.height for im in ims)
    w=sum(im.width for im in ims)+max(0,len(ims)-1)*8
    panel=Image.new('RGBA',(w,h),'#263041')
    x=0
    for im in ims:
        panel.paste(im,(x,0))
        x+=im.width+8
    out=Path(out);out.parent.mkdir(parents=True,exist_ok=True)
    panel.save(out)
    return {'preview':str(out),'images':len(ims),'objective':objective,'logical_crop':v['crop']}
