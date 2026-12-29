"""The encoded rows of a request's pictures: one picture's in memory at a time, and the vision lock for bookkeeping only."""
import errno
import io
import threading
import tracemalloc
import unittest
from unittest import mock

from serve.engine.errors import EngineError
from serve.engine.media_file import MEDIA_HEAD
from serve.engine.process_prefix import prefix_key
from serve.util.digest import BLOCK, file_digest
from serve.tests.test_vision_cache import blobs, carried, dynamic, encodes_as, handed, key, sidecar, stored

ROWS = 400_000                      # bytes of a picture's rows here



def whole(file, size: int) -> list[bytes]:
    """The rows in a request's file that carries them all, `size` bytes for each."""
    data, step = file.path.read_bytes(), MEDIA_HEAD.size + size
    return [data[at + MEDIA_HEAD.size:at + step] for at in range(0, len(data), step)]


class Rows(unittest.TestCase):
    def each(self):
        for make in (dynamic, sidecar):
            v = make()
            self.addCleanup(v._close_workdir)
            yield v

    def test_a_request_holds_one_pictures_rows_at_a_time(self):
        # 44 scanned pages are 2.4 GB of rows on Muse Glimmer
        for v in self.each():
            encodes_as(v, lambda image: image[:1] * ROWS)
            pages = [bytes([n]) + b"page" for n in range(80)]
            v.encode([b"first"])                                # what the first one imports
            for state in ("new", "cached"):
                tracemalloc.start()
                try:
                    file, counts = v.encode(pages)
                    peak = tracemalloc.get_traced_memory()[1]
                finally:
                    tracemalloc.stop()
                self.assertEqual((len(counts), file.path.stat().st_size), (80, 80 * (ROWS + 24)))
                self.assertLess(peak, 3 * max(ROWS, BLOCK), (state, peak))

    def test_a_videos_rows_are_never_in_memory_whole(self):
        # a clip of five minutes has 1.9 GB of rows on Muse Glimmer
        rows = b"rows" * (12 << 20)
        for v in self.each():
            v._encv = lambda video, out, words: out.write_bytes(rows) and "OK 3 3 2 12 0.3,1.5,2.4"
            v.encode([b"first"])
            for state in ("new", "cached"):
                tracemalloc.start()
                try:
                    file, _ = v.encode_media([("video", b"clip", {})])
                    peak = tracemalloc.get_traced_memory()[1]
                finally:
                    tracemalloc.stop()
                self.assertTrue(whole(file, len(rows)) == [rows], state)
                self.assertLess(peak, len(rows) // 3, (state, peak))

    def test_rows_that_do_not_verify_leave_nothing_in_the_requests_file(self):
        # they are found wrong only at their end, when a part of them is in the file already
        for v in self.each():
            encodes_as(v, lambda image: image * ROWS)
            v.encode(blobs(["a", "b", "c"]))
            stored(v, "b").write_bytes(b"evil" * 2 * ROWS)      # longer than what comes in its place
            file, _ = v.encode(blobs(["a", "b", "c"]))
            self.assertTrue(whole(file, ROWS) == [b"a" * ROWS, b"b" * ROWS, b"c" * ROWS])       # (a list of what differs takes minutes)

    def test_a_full_disk_is_not_taken_for_rows_that_do_not_verify(self):
        for v in self.each():
            v.encode(blobs(["a"]))

            class Full(io.BytesIO):
                def write(self, _):
                    raise OSError(errno.ENOSPC, "no space")
            with self.assertRaises(OSError):
                v._read_verified(key("a"), out=Full())
            self.assertIn(key("a"), v.cache)

    def test_nothing_is_encoded_read_or_digested_under_the_vision_lock(self):
        for v in self.each():
            def free(image, v=v):
                self.assertTrue(v.lock.acquire(blocking=False), "the encoder was asked with the vision lock held")
                v.lock.release()
                return image
            encodes_as(v, free)
            with mock.patch("serve.engine.vision.sha256", side_effect=lambda *data: free(__import__("hashlib").sha256(b"".join(data)).hexdigest())), \
                    mock.patch("serve.engine.vision.file_digest", side_effect=lambda *a: free(file_digest(*a))) as files:
                file, _ = v.encode(blobs(["a", "b"]))
                file.read()
                v._encv = lambda video, out, words: free(out.write_bytes(b"rows")) and "OK 3 3 2 12 0.3,1.5,2.4"
                v.encode_media([("video", b"clip", {}), ("image", b"a", None)])
                self.assertTrue(file.supply("media rows needed 0") is False)        # it carries both already
                again, _ = v.encode(blobs(["a", "b"]))
                self.assertTrue(again.supply("media rows needed 0,1"))

    def test_rows_that_are_gone_when_the_file_is_written_are_encoded_again_once(self):
        for v in self.each():
            v.encode(blobs(["a", "b"]))
            stored(v, "b").write_bytes(b"evil")
            seen = handed(v)
            self.assertEqual((carried(v.encode(blobs(["a", "b"]))[0]), seen), ([b"sve", b"sve"], [b"b"]))
            stored(v, "b").write_bytes(b"evil")
            seen = handed(v)
            remember = v._remember

            def spoiled(k, *a, **kw):
                media = remember(k, *a, **kw)
                v.cache[k][0].write_bytes(b"evil")
                return media
            v._remember = spoiled
            with self.assertRaises(EngineError):                                     # a 500, not the picture's fault
                v.encode(blobs(["a", "b"]))
            self.assertEqual((seen, v.pinned), ([b"b"], {}))
            self.assertEqual(len(list(v.dir.glob("req-*.sve"))), 2)                 # the two good requests' files alone

    def test_two_requests_with_the_same_new_picture(self):
        # nobody holds a lock while the picture is encoded: whoever comes second keeps the first one's rows
        for v in self.each():
            both = threading.Barrier(2, timeout=10)
            encodes_as(v, lambda image: b"%d" % both.wait() + b"ow")
            files = [None, None]

            def run(n, v=v, files=files):
                files[n] = v.encode(blobs(["a"]))[0]
            threads = [threading.Thread(target=run, args=(n,)) for n in range(2)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(10)
            self.assertEqual(carried(files[0]), carried(files[1]))
            self.assertEqual((list(v.cache), v.cache_bytes, v.pinned), ([key("a")], 3, {}))
            self.assertEqual([p for p in v.dir.glob("*.sve") if not p.name.startswith("req-")], [stored(v, "a")])

    def test_requests_are_told_apart_by_their_media_without_reading_the_file(self):
        for v in self.each():
            encodes_as(v, lambda image: image * 3)
            files = [v.encode(blobs(names))[0] for names in (["a"], ["a"], ["b"], ["a", "b"], ["a", "a"])]
            files[0].read()
            files.append(v.encode(blobs(["a"]))[0])                                  # by its name
            with mock.patch("builtins.open", side_effect=AssertionError("the file was read")):
                keys = [prefix_key({}, f, None, False) for f in files]
            self.assertEqual(keys[0], keys[1])
            self.assertEqual(len(set(keys)), 5)


if __name__ == "__main__":
    unittest.main()
