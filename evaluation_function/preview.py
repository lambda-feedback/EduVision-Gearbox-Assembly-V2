from typing import Any

from lf_toolkit.preview import Params, Preview, Result

from .inputs import collect_sources
from .progress import report_link


def preview_function(response: Any, params: Params) -> Result:
    """
    Feedback shown before submitting: the number of photos and a link to the
    live report. The photos are not downloaded or analysed here (that takes
    much longer and starts after submitting); the report page waits for the
    analysis and then shows its steps and results as they appear.
    """
    try:
        count = len(collect_sources(response))
        if count == 0:
            return _preview("No photos yet.")
        photos = f"{count} photo{'' if count == 1 else 's'}"
        if count < 4:
            text = (f"{photos} uploaded. 4-10 photos from different sides "
                    "are recommended.")
        else:
            text = f"{photos} ready to submit."
        link = report_link(response)
        if link:
            text += ("\n\nAfter you submit, you can watch the analysis live "
                     f"and see the results here: [Open the live report]({link})"
                     "\n\nThe link changes if you add or remove photos.")
        return _preview(text)
    except Exception as e:
        return _preview(str(e))


def _preview(text):
    return Result(preview=Preview(latex="", sympy="", feedback=text))
