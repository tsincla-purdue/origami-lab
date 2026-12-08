// Convert sheet coordinates through the shared SVG scene transform.
export const onPaper = (page, x, y) => page.locator('#paper-scene').evaluate((scene, point) => {
  const screen = new DOMPoint(...point).matrixTransform(scene.getScreenCTM());
  return [screen.x, screen.y];
}, [x,y]);

export const waitHuman = (page, remaining = null) => page.waitForFunction(expected =>
  document.querySelector('#paper').dataset.turn === 'human' &&
  (expected === null || Number(document.querySelector('#moves').textContent) === expected), remaining, {timeout: 90_000});
