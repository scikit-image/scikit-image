"""Custom Sphinx extensions for scikit-image's docs.

Have a look at the `setup` function to see what kind of functionality is added.
"""

import re
from pathlib import Path

from docutils.parsers.rst import directives
from docutils.parsers.rst.directives.images import Image
from sphinx.util import logging
from sphinx.directives.other import TocTree
from sphinx.domains.python import PythonDomain


logger = logging.getLogger(__name__)


def natural_sort_key(item):
    """Transform entries into tuples that can be sorted in natural order [1]_.

    This can be passed to the "key" argument of Python's `sorted` function.

    Parameters
    ----------
    item :
        Item to generate the key from. `str` is called on this item before generating
        the key.

    Returns
    -------
    key : tuple[str or int]
        Key to sort by.

    Examples
    --------
    >>> natural_sort_key("release_notes_2.rst")
    ('release_notes_', 2, '.rst')
    >>> natural_sort_key("release_notes_10.rst")
    ('release_notes_', 10, '.rst')
    >>> sorted(["10.b", "2.c", "100.a"], key=natural_sort_key)
    ['2.c', '10.b', '100.a']

    References
    ----------
    .. [1] https://en.wikipedia.org/wiki/Natural_sort_order
    """
    splitted = re.split(r"(\d+)", str(item))
    key = tuple(int(x) if x.isdigit() else x for x in splitted)
    return key


class NaturalSortedTocTree(TocTree):
    """Directive that sorts all TOC entries in natural order by their file names.

    Behaves similar to Sphinx's default ``toctree`` directive. The ``reversed`` option
    is respected, though the given order of entries (or globbed entries) is ignored.
    """

    def parse_content(self, toctree):
        ret = super().parse_content(toctree)
        reverse = 'reversed' in self.options
        toctree['entries'] = sorted(
            toctree['entries'], key=natural_sort_key, reverse=reverse
        )
        return ret


RANDOM_JS_TEMPLATE = '''\

   function insert_gallery() {
       var images = {{IMAGES}};
       var links = {{LINKS}};

       ix = Math.floor(Math.random() * images.length);
       document.write(
'{{GALLERY_DIV}}'.replace('IMG', images[ix]).replace('URL', links[ix])
       );

       console.log('{{GALLERY_DIV}}'.replace('IMG', images[ix]).replace('URL', links[ix]));
   };

'''


GALLERY_DIV = '''\
<div class="gallery_image">
      <a href="URL"><img src="IMG"/></a>
</div>\
'''


def write_random_js(app, exception):
    """Generate a javascript snippet that links to a random gallery example."""
    if app.builder.format != "html":
        logger.debug(
            "[skimage_extensions] skipping generation of random.js for non-html build"
        )
        return

    build_dir = Path(app.outdir)
    random_js_path = Path(app.outdir) / "_static/random.js"

    image_urls = []
    tutorial_urls = []
    url_root = "https://scikit-image.org/docs/dev/"
    examples = build_dir.rglob("auto_examples/**/plot_*.html")
    for example in examples:
        page = example.relative_to(build_dir)
        image_source = page.parent / f"images/sphx_glr_{example.stem}_001.png"
        # `app.env.images` maps the source path of each image that pages refer to, to
        # its unique name in `_images`. It has gallery figures due to `GalleryImage`.
        if image_source.as_posix() not in app.env.images:
            continue  # No figure to show for this example.
        _, image_name = app.env.images[image_source.as_posix()]
        image_url = f'{url_root}_images/{image_name}'
        tutorial_url = f'{url_root}{page}'
        image_urls.append(image_url)
        tutorial_urls.append(tutorial_url)

    if tutorial_urls == 0:
        logger.error(
            "[skimage_extensions] did not find any gallery examples while creating %s",
            random_js_path,
        )
        return

    content = RANDOM_JS_TEMPLATE.replace('{{IMAGES}}', str(image_urls))
    content = content.replace('{{LINKS}}', str(tutorial_urls))
    content = content.replace('{{GALLERY_DIV}}', ''.join(GALLERY_DIV.split('\n')))

    random_js_path.parent.mkdir(parents=True, exist_ok=True)
    with open(random_js_path, 'w') as file:
        file.write(content)
    logger.info(
        "[skimage_extensions] created %s with %i possible targets",
        random_js_path,
        len(tutorial_urls),
    )


def check_examples_section(app, what, name, obj, options, lines):
    """Warn when a public function or class is missing an Examples docstring section."""
    if what not in ('function', 'class'):
        return
    if name.split('.')[-1].startswith('_'):
        return
    if not name.startswith('skimage2.'):
        return
    # numpydoc processes docstrings before this handler runs, converting the
    # raw "Examples\n--------" section header into ".. rubric:: Examples" in
    # `lines`.
    if not any('rubric:: Examples' in line for line in lines):
        logger.warning(
            '%s has no Examples section in its docstring', name, type='skimage2'
        )


class SkimagePythonDomain(PythonDomain):
    """Python domain that resolves ambiguous references within the current package.

    The API docs contain both ``skimage`` and ``skimage2``, which share
    docstrings. A relative reference such as ``:func:`~.exposure.histogram```
    matches an object in each package. Prefer the match in the top-level
    package of the module that contains the reference.
    """

    def find_obj(self, env, modname, classname, name, type, searchmode=0):
        matches = super().find_obj(env, modname, classname, name, type, searchmode)
        if len(matches) > 1 and modname:
            # The trailing dot keeps "skimage." from matching "skimage2.".
            package = modname.split(".")[0] + "."
            local = [match for match in matches if match[0].startswith(package)]
            if local:
                matches = local
        return matches


class GalleryImage(Image):
    """Replace Sphinx-Gallery's ``image-sg`` directive with a standard Sphinx image.

    Sphinx-Gallery has its own image directive ``image-sg``.  This allows the
    user to specify a ``srcset`` of images, at different resolutions.  We don't
    use this feature.  The ``image-sg`` directive makes an ``imgsgnode``, which
    Sphinx does not record. During HTML build, Sphinx-Gallery's node visitor
    copies the image to ``_images`` under its original name, which derives from
    the example's file name.  This bypasses the standard Sphinx deduplication
    of image filenames.

    In contrast, a standard image directive causes Sphinx to create an
    ``image`` node, give the image a unique file name, and record the file
    name in ``app.env.images``.  The HTML build copies the file to ``_images``
    with that file name.

    The ``skimage`` and ``skimage2`` galleries use the same file names, so, if
    we used the ``image-sg`` directive, one gallery's figures would overwrite
    the other's.

    The ``setup()`` function in this module replaces Sphinx-Gallery's
    ``image-sg`` directive with this one.  It inherits from ``Image``, and so
    creates a standard ``image`` node.
    """

    # Sphinx-Gallery writes a `srcset` option for every figure.  It lists one image,
    # unless we set `image_srcset` in `sphinx_gallery_conf`.
    option_spec = {**Image.option_spec, "srcset": directives.unchanged}

    def run(self):
        # Error if a directive attempted to specify multiple source images.
        if "," in self.options.pop("srcset", ""):
            raise self.error(
                "`GalleryImage` does not support more than one image in `srcset`; "
                "check `image_srcset` in `sphinx_gallery_conf`"
            )
        return super().run()


def setup(app):
    app.add_domain(SkimagePythonDomain, override=True)
    app.add_directive('naturalsortedtoctree', NaturalSortedTocTree)
    app.add_directive('image-sg', GalleryImage, override=True)
    app.connect('autodoc-process-docstring', check_examples_section)
    app.connect('build-finished', write_random_js)
    return {'parallel_read_safe': True}
