lmcache fsck
============

The ``lmcache fsck`` command checks an FS L2 cache directory without modifying
it. It answers "is this cache directory healthy?" for the FS adapters, whose
files are opaque once the process that wrote them is gone.

.. note::

   This command requires the full ``lmcache`` install. The lightweight
   ``lmcache-cli`` wheel does not ship the object-key decoder it uses.

.. code-block:: bash

   lmcache fsck /mnt/lmcache-l2

.. code-block:: text

   Scanned 12840 files under /mnt/lmcache-l2
   Found 2 problems: 1 staging_leftover, 1 undecodable_name
     [staging_leftover] cache/a.data.tmp: staging file with a .tmp suffix
     [undecodable_name] cache/README.txt: name does not decode to an object key

The scan is read-only: it never renames, deletes or rewrites a file, and it
does not modify timestamps.

Findings
--------

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Kind
     - Meaning
   * - ``undecodable_name``
     - The file name does not decode to an object key. Digest names
       (``l-<sha256>.data``) are reported here because the original key is not
       recoverable from the name.
   * - ``zero_byte_file``
     - A file whose name decodes but which has no bytes, so it cannot be a
       complete object.
   * - ``staging_leftover``
     - A staging file the writer did not rename into place: a ``.tmp`` file, or
       a file under the configured ``relative_tmp_dir``.
   * - ``duplicate_key``
     - Two names decode to the same object key; the second one is reported.

Options
-------

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Flag
     - Description
   * - ``PATH``
     - FS L2 ``base_path`` to scan (positional, required).
   * - ``--tmp-dir REL``
     - The adapter's ``relative_tmp_dir``, when one is configured. Files under
       it are reported as staging leftovers. Absolute paths and ``..`` are
       rejected.
   * - ``--json``
     - Print a machine-readable JSON report. ``--format json`` does the same.
   * - ``--workers N``
     - Number of threads used to inspect files (default: 1).
   * - ``--format``
     - Output format: ``terminal`` (default) or ``json``.
   * - ``--output PATH``
     - Also write the report to a file.
   * - ``-q`` / ``--quiet``
     - Suppress stdout output. Exit code only.

JSON Output
-----------

.. code-block:: bash

   lmcache fsck /mnt/lmcache-l2 --json

.. code-block:: json

   {
     "root": "/mnt/lmcache-l2",
     "files_scanned": 12840,
     "clean": false,
     "counts": {
       "staging_leftover": 1,
       "undecodable_name": 1
     },
     "findings": [
       {
         "kind": "staging_leftover",
         "path": "cache/a.data.tmp",
         "detail": "staging file with a .tmp suffix"
       },
       {
         "kind": "undecodable_name",
         "path": "cache/README.txt",
         "detail": "name does not decode to an object key"
       }
     ]
   }

Exit Codes
----------

.. list-table::
   :header-rows: 1
   :widths: 15 85

   * - Code
     - Meaning
   * - ``0``
     - The directory is clean.
   * - ``1``
     - The scan found at least one problem.
   * - ``2``
     - Usage error: the path is not a directory, or ``--tmp-dir`` is invalid.
