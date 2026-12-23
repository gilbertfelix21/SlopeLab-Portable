"""End-to-end checks for the Streamlit controls and groundwater chart."""
from streamlit.testing.v1 import AppTest
from pathlib import Path

def main():
    app=AppTest.from_file(str(Path(__file__).with_name('app.py')),default_timeout=240)
    def click(name):
        next(b for b in app.button if b.label==name).click().run()
        assert not app.exception and not app.error
    def fields():
        return {x.key[6:] for x in app.number_input}
    def strip():
        return next(x.proto.body for x in app.get("html") if "Water level at toe" in x.proto.body)
    app.run()
    assert not app.exception, [e.message for e in app.exception]
    assert sum('class="sl-method"' in h.proto.body for h in app.get("html"))==3 and len(app.tabs)==4
    basic={'height','angle','gamma','cohesion','phi','phi_b','intensity','duration'}
    assert fields()==basic
    comparison=app.session_state['result'].comparison()
    assert abs(comparison[1]['minimum']-1.32808914)<1e-6
    app.toggle(key='advanced').set_value(True).run()
    assert fields()==basic|{'depth','water_table','post'}
    app.number_input(key='input_water_table').set_value(.5).run()
    app.toggle(key='advanced').set_value(False).run()
    assert fields()==basic
    click('Run analysis')
    click('Reset')
    print(strip(),flush=True)
    assert '-0.500 m' in strip()
    app.select_slider[0].set_value(1.).run()
    print(strip(),flush=True)
    assert '+500.0 mm' in strip()
    app.number_input(key='input_intensity').set_value(0.)
    click('Run analysis')
    assert '-0.500 m' in strip()
    for row in app.session_state['result'].comparison():
        assert abs(row['no_rain']-row['minimum'])<1e-6
    print('Basic and advanced, friction, water table, reset, time slider and zero rain passed.')

if __name__=='__main__':
    main()
