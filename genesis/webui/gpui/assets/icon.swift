import AppKit
let N: CGFloat = 1024
let img = NSImage(size: NSSize(width: N, height: N))
let rep = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: Int(N), pixelsHigh: Int(N), bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0)!
NSGraphicsContext.saveGraphicsState()
NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)
let ctx = NSGraphicsContext.current!.cgContext
// macOS icon tile: 824pt square centred, continuous-ish corner radius.
let tile = CGRect(x: 100, y: 100, width: 824, height: 824)
let path = CGPath(roundedRect: tile, cornerWidth: 185, cornerHeight: 185, transform: nil)
ctx.saveGState()
ctx.setShadow(offset: CGSize(width: 0, height: -10), blur: 28, color: NSColor.black.withAlphaComponent(0.3).cgColor)
ctx.addPath(path); ctx.setFillColor(NSColor.white.cgColor); ctx.fillPath()
ctx.restoreGState()
ctx.saveGState()
ctx.addPath(path); ctx.clip()
let grad = CGGradient(colorsSpace: CGColorSpaceCreateDeviceRGB(), colors: [NSColor(white: 1.0, alpha: 1).cgColor, NSColor(white: 0.93, alpha: 1).cgColor] as CFArray, locations: [0, 1])!
ctx.drawLinearGradient(grad, start: CGPoint(x: 512, y: 924), end: CGPoint(x: 512, y: 100), options: [])
// Apple's icon template grid.
ctx.setStrokeColor(NSColor(white: 0.70, alpha: 1).cgColor)
ctx.setLineWidth(5)
let c = CGPoint(x: 512, y: 512), s: CGFloat = 824, o: CGFloat = 100
ctx.move(to: CGPoint(x: o, y: o)); ctx.addLine(to: CGPoint(x: o+s, y: o+s))
ctx.move(to: CGPoint(x: o, y: o+s)); ctx.addLine(to: CGPoint(x: o+s, y: o))
ctx.move(to: CGPoint(x: c.x, y: o)); ctx.addLine(to: CGPoint(x: c.x, y: o+s))
ctx.move(to: CGPoint(x: o, y: c.y)); ctx.addLine(to: CGPoint(x: o+s, y: c.y))
for f in [0.309, 0.691] as [CGFloat] {
  ctx.move(to: CGPoint(x: o+s*f, y: o)); ctx.addLine(to: CGPoint(x: o+s*f, y: o+s))
  ctx.move(to: CGPoint(x: o, y: o+s*f)); ctx.addLine(to: CGPoint(x: o+s, y: o+s*f))
}
ctx.strokePath()
for r in [s*0.5*0.94, s*0.191] {
  ctx.strokeEllipse(in: CGRect(x: c.x-r, y: c.y-r, width: 2*r, height: 2*r))
}
// Inner rounded rects: the portrait and landscape keylines.
ctx.addPath(CGPath(roundedRect: CGRect(x: o+s*0.191, y: o+s*0.09, width: s*0.618, height: s*0.82), cornerWidth: 60, cornerHeight: 60, transform: nil))
ctx.addPath(CGPath(roundedRect: CGRect(x: o+s*0.09, y: o+s*0.191, width: s*0.82, height: s*0.618), cornerWidth: 60, cornerHeight: 60, transform: nil))
ctx.strokePath()
ctx.restoreGState()
NSGraphicsContext.restoreGraphicsState()
try! rep.representation(using: .png, properties: [:])!.write(to: URL(fileURLWithPath: CommandLine.arguments[1]))
