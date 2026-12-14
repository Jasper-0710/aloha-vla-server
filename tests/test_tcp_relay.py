"""Byte transparency, half-close behavior and source-IP access for the relay."""
from contextlib import contextmanager
import socket
import socketserver
import threading
import unittest

from lingbot_pillow_inference.tcp_relay import make_relay


@contextmanager
def running(server):
    thread = threading.Thread(target=server.serve_forever,
                              kwargs={'poll_interval': 0.01}, daemon=True)
    thread.start()
    try:
        yield server.server_address
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


class RelayTests(unittest.TestCase):
    def test_bidirectional_bytes_and_half_close(self):
        seen = []

        class Echo(socketserver.BaseRequestHandler):
            def handle(self):
                received = bytearray()
                while data := self.request.recv(8192):
                    received.extend(data)
                seen.append(bytes(received))
                self.request.sendall(bytes(received)[::-1])

        payload = bytes(range(256)) * 1024
        with running(socketserver.TCPServer(('127.0.0.1', 0), Echo)) as target:
            with running(make_relay(('127.0.0.1', 0), target, ['127.0.0.1'], 2)) as address:
                with socket.create_connection(address, timeout=3) as client:
                    client.sendall(payload)
                    client.shutdown(socket.SHUT_WR)
                    response = bytearray()
                    while data := client.recv(8192):
                        response.extend(data)
                self.assertEqual(bytes(response), payload[::-1])
        self.assertEqual(seen, [payload])

    def test_rejects_unlisted_source_ip(self):
        with running(make_relay(('127.0.0.1', 0), ('127.0.0.1', 1), ['192.0.2.1'], 2)) as address:
            with socket.create_connection(address, timeout=3) as client:
                self.assertEqual(client.recv(1), b'')

    def test_missing_target_closes_connection(self):
        with socket.socket() as unused:
            unused.bind(('127.0.0.1', 0))
            target = unused.getsockname()
            with running(make_relay(('127.0.0.1', 0), target, ['127.0.0.1'], 2)) as address:
                with socket.create_connection(address, timeout=3) as client:
                    self.assertEqual(client.recv(1), b'')


if __name__ == '__main__':
    unittest.main()
